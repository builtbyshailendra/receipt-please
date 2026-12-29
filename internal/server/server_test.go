package server

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/builtbyshailendra/receipt-please/internal/engine"
	"github.com/builtbyshailendra/receipt-please/internal/gguf"
	"github.com/builtbyshailendra/receipt-please/internal/model"
	"github.com/builtbyshailendra/receipt-please/internal/tiny"
	"github.com/builtbyshailendra/receipt-please/internal/tokenizer"
)

// slow makes the tiny model as slow as a big one, so that requests get into each other's way.
type slow struct{ *model.Model }

func (s slow) Step(rows []model.Row) [][]float32 {
	time.Sleep(time.Duration(len(rows)+5) * 100 * time.Microsecond)
	return s.Model.Step(rows)
}

func start(t *testing.T, change func(*Server)) *httptest.Server {
	t.Helper()
	f, err := gguf.Read(tiny.File())
	if err != nil {
		t.Fatal(err)
	}
	words, err := tokenizer.New(f)
	if err != nil {
		t.Fatal(err)
	}
	m, err := model.New(f, 1)
	if err != nil {
		t.Fatal(err)
	}
	e := engine.New(slow{m}, tiny.Longest, words.End, engine.Settings{Memory: 1024, Batch: 32, Reuse: "own"})
	e.Warm()
	ctx, stop := context.WithCancel(context.Background())
	go e.Run(ctx)
	s := &Server{Engine: e, Words: words, Name: "tiny", Longest: tiny.Longest}
	if change != nil {
		change(s)
	}
	h := httptest.NewServer(s.Handler())
	t.Cleanup(func() { h.Close(); stop() })
	return h
}

func ask(t *testing.T, url, body string, head ...string) (*http.Response, map[string]any) {
	t.Helper()
	r, _ := http.NewRequest("POST", url+"/v1/chat/completions", strings.NewReader(body))
	for i := 0; i+1 < len(head); i += 2 {
		r.Header.Set(head[i], head[i+1])
	}
	res, err := http.DefaultClient.Do(r)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	var v map[string]any
	if err := json.NewDecoder(res.Body).Decode(&v); err != nil {
		t.Fatal(err)
	}
	return res, v
}

func get(t *testing.T, url string, head ...string) (int, string) {
	t.Helper()
	r, _ := http.NewRequest("GET", url, nil)
	for i := 0; i+1 < len(head); i += 2 {
		r.Header.Set(head[i], head[i+1])
	}
	res, err := http.DefaultClient.Do(r)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	b, _ := io.ReadAll(res.Body)
	return res.StatusCode, string(b)
}

const hello = `{"messages":[{"role":"user","content":"hello"}],"max_tokens":12,"seed":5,"user":"ann"`

func TestAnswerAndReceipt(t *testing.T) {
	h := start(t, nil)
	res, v := ask(t, h.URL, hello+"}")
	if res.StatusCode != 200 {
		t.Fatal(v)
	}
	use, slip := v["usage"].(map[string]any), v["receipt"].(map[string]any)
	whole := slip["whole"].(map[string]any)
	total := slip["total_seconds"].(float64)
	if use["completion_tokens"].(float64) != slip["written_tokens"].(float64) || math.Abs(whole["reading"].(float64)+whole["writing"].(float64)+whole["server"].(float64)-total) > 1e-6 {
		t.Errorf("%v", v)
	}
	status, text := get(t, h.URL+res.Header.Get("X-Receipt"))
	if status != 200 || !strings.Contains(text, "RECEIPT") || !strings.Contains(text, "Total") {
		t.Error(status, text)
	}
	if status, _ = get(t, h.URL+"/receipts/nothing"); status != 404 {
		t.Error(status)
	}
}

func TestStreamSaysTheSame(t *testing.T) {
	h := start(t, nil)
	_, v := ask(t, h.URL, hello+"}")
	want := v["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)["content"].(string)
	res, err := http.Post(h.URL+"/v1/chat/completions", "application/json", strings.NewReader(hello+`,"stream":true,"stream_options":{"include_usage":true}}`))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	got, finish, receipt, done := "", "", false, false
	lines := bufio.NewScanner(res.Body)
	for lines.Scan() {
		data, ok := strings.CutPrefix(lines.Text(), "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			done = true
			continue
		}
		var c reply
		if err := json.Unmarshal([]byte(data), &c); err != nil {
			t.Fatal(err, data)
		}
		if s, ok := c.Choices[0].Delta["content"].(string); ok {
			got += s
		}
		if c.Choices[0].Finish != nil {
			finish, receipt = *c.Choices[0].Finish, c.Receipt != nil && c.Usage != nil
		}
	}
	if got != want || finish == "" || !receipt || !done {
		t.Errorf("the stream said %q (%s, %v, %v), and the whole answer was %q", got, finish, receipt, done, want)
	}
}

func TestBadRequests(t *testing.T) {
	h := start(t, nil)
	for _, body := range []string{`{`, `{}`, `{"messages":[]}`, `{"messages":[{"role":"root","content":"x"}]}`, hello + `,"temperature":-1}`, hello + `,"top_p":0}`,
		`{"messages":[{"role":"user","content":"` + strings.Repeat("x ", 600) + `"}]}`} {
		if res, v := ask(t, h.URL, body); res.StatusCode != 400 || v["error"] == nil {
			t.Errorf("%.60s: %d %v", body, res.StatusCode, v)
		}
	}
}

func TestBusy(t *testing.T) {
	h := start(t, nil)
	var wg sync.WaitGroup
	for i := range 6 {
		wg.Go(func() {
			ask(t, h.URL, fmt.Sprintf(`{"messages":[{"role":"user","content":"%s"}],"max_tokens":100,"user":"u%d"}`, strings.Repeat("abcdefg ", 45), i))
		})
	}
	time.Sleep(60 * time.Millisecond)
	res, v := ask(t, h.URL, hello+`,"patience":0.01}`)
	if res.StatusCode != 429 || res.Header.Get("Retry-After") == "" {
		t.Errorf("%d %v", res.StatusCode, v)
	}
	wg.Wait()
}

func TestStrangersSeeNoNames(t *testing.T) {
	h := start(t, func(s *Server) { s.Key = "secret" })
	var wg sync.WaitGroup
	wg.Go(func() {
		ask(t, h.URL, `{"messages":[{"role":"user","content":"`+strings.Repeat("abcdefg ", 40)+`"}],"max_tokens":60,"user":"ann"}`)
	})
	time.Sleep(20 * time.Millisecond)
	res, v := ask(t, h.URL, strings.Replace(hello, "ann", "ben", 1)+"}")
	wg.Wait()
	if b, _ := json.Marshal(v); strings.Contains(string(b), `"ann"`) {
		t.Errorf("ben can see that ann is here: %s", b)
	}
	for _, accept := range []string{"text/plain", "application/json"} {
		if _, text := get(t, h.URL+res.Header.Get("X-Receipt"), "Accept", accept); strings.Contains(text, "ann") {
			t.Error("ben can see that ann is here:", text)
		}
		if _, text := get(t, h.URL+res.Header.Get("X-Receipt"), "Accept", accept, "Authorization", "Bearer secret"); !strings.Contains(text, "ann") {
			t.Error("the operator can't see who it was:", text)
		}
	}
	for _, path := range []string{"/receipts", "/metrics", "/state", "/recording", "/steps"} {
		if status, _ := get(t, h.URL+path); status != 403 {
			t.Error(path, status)
		}
	}
	if status, text := get(t, h.URL+"/metrics", "Authorization", "Bearer secret"); status != 200 || !strings.Contains(text, `receipt_requests_total{end="answered"} 2`) || !strings.Contains(text, `receipt_delay_seconds_total{user="ann"}`) {
		t.Error(status, text)
	}
}

// A web page in the operator's browser could send requests to this computer. It must not learn anything.
func TestOtherWebPagesSeeNothing(t *testing.T) {
	h := start(t, nil)
	if status, _ := get(t, h.URL+"/state"); status != 200 {
		t.Error("the same computer is locked out", status)
	}
	if status, _ := get(t, h.URL+"/state", "Sec-Fetch-Site", "cross-site"); status != 403 {
		t.Error("another web page got in", status)
	}
	r, _ := http.NewRequest("GET", h.URL+"/state", nil)
	r.Host = "evil.example"
	res, err := http.DefaultClient.Do(r)
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	if res.StatusCode != 403 {
		t.Error("another name for this computer got in", res.StatusCode)
	}
}

func TestSettings(t *testing.T) {
	h := start(t, nil)
	put := func(body string) int {
		r, _ := http.NewRequest("PUT", h.URL+"/settings", strings.NewReader(body))
		res, err := http.DefaultClient.Do(r)
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
		return res.StatusCode
	}
	if put(`{"fair":true}`) != 200 || put(`{"batch":0}`) != 400 || put(`{"reuse":"maybe"}`) != 400 {
		t.Error("settings")
	}
	if _, text := get(t, h.URL+"/state"); !strings.Contains(text, `"fair":true`) || !strings.Contains(text, `"batch":32`) {
		t.Error(text)
	}
}

func TestStopWords(t *testing.T) {
	f, _ := gguf.Read(tiny.File())
	words, _ := tokenizer.New(f)
	for _, c := range []struct {
		text, stop, want string
		over             bool
	}{
		{"one two three", "", "one two three", false},
		{"one two three", "two", "one ", true},
		{"one tw", "two", "one tw", false}, // it could have become the stop word, but the answer ended
		{"naïve 😀!", "", "naïve 😀!", false},
	} {
		w := &writer{words: words, stop: []string{c.stop}}
		got := ""
		for _, id := range words.Encode(c.text) {
			piece := w.add(id)
			if !strings.HasPrefix(c.text, got+piece) {
				t.Errorf("%q: %q came too early", c.text, piece)
			}
			got += piece
		}
		if got += w.rest(); got != c.want || w.over != c.over {
			t.Errorf("%q: %q %v", c.text, got, w.over)
		}
	}
}
