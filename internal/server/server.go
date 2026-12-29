// Package server is the way in from the network. It speaks the language of OpenAI's chat API, so existing programs work with it.
package server

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/builtbyshailendra/receipt-please/internal/engine"
	"github.com/builtbyshailendra/receipt-please/internal/tokenizer"
)

// Server answers HTTP requests.
type Server struct {
	Engine   *engine.Engine
	Words    *tokenizer.Tokenizer
	Name     string        // of the model
	Longest  int           // tokens in a conversation
	Patience time.Duration // for requests that don't bring their own
	Key      string        // the operator's key. Without one, only the same computer sees everything
	Page     http.Handler

	metrics metrics
	watch   watchers
}

// Handler returns the whole server.
func (s *Server) Handler() http.Handler {
	s.Engine.Watch = func(x engine.Step) { s.watch.tell(x) }
	s.Engine.Ended = func(r *engine.Receipt) { s.watch.tell(r) }
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.chat)
	mux.HandleFunc("GET /v1/models", s.models)
	mux.HandleFunc("GET /receipts/{id}", s.receipt)
	mux.HandleFunc("GET /receipts", s.operator(s.receipts))
	mux.HandleFunc("GET /recording", s.operator(s.recording))
	mux.HandleFunc("GET /steps", s.operator(s.steps))
	mux.HandleFunc("GET /state", s.operator(s.state))
	mux.HandleFunc("PUT /settings", s.operator(s.settings))
	mux.HandleFunc("GET /metrics", s.operator(s.showMetrics))
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) { fmt.Fprintln(w, "ok") })
	if s.Page != nil {
		mux.Handle("GET /", s.Page)
	}
	return mux
}

func send(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func refuse(w http.ResponseWriter, status int, kind, format string, a ...any) {
	send(w, status, map[string]any{"error": map[string]any{"message": fmt.Sprintf(format, a...), "type": kind}})
}

func bearer(r *http.Request) string {
	key, _ := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	return key
}

func (s *Server) isOperator(r *http.Request) bool {
	if s.Key != "" {
		return subtle.ConstantTimeCompare([]byte(bearer(r)), []byte(s.Key)) == 1
	}
	host, _, _ := net.SplitHostPort(r.RemoteAddr)
	ip := net.ParseIP(host)
	// A web page in somebody's browser also comes from the same computer. Browsers say which page it was, or use another host name.
	from := r.Header.Get("Sec-Fetch-Site")
	name, _, err := net.SplitHostPort(r.Host)
	if err != nil {
		name = r.Host
	}
	at := net.ParseIP(name)
	return ip != nil && ip.IsLoopback() && (from == "" || from == "same-origin" || from == "none") && (name == "localhost" || at != nil && at.IsLoopback())
}

func (s *Server) operator(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !s.isOperator(r) {
			refuse(w, http.StatusForbidden, "forbidden", "only the operator can see this. Send the operator's key, or ask from the same computer")
			return
		}
		h(w, r)
	}
}

type question struct {
	Model       string              `json:"model"`
	Messages    []tokenizer.Message `json:"messages"`
	Most        *int                `json:"max_tokens"`
	Most2       *int                `json:"max_completion_tokens"`
	Temperature *float64            `json:"temperature"`
	TopP        *float64            `json:"top_p"`
	Seed        *uint64             `json:"seed"`
	Stream      bool                `json:"stream"`
	Options     struct {
		Usage bool `json:"include_usage"`
	} `json:"stream_options"`
	Stop     stops    `json:"stop"`
	User     string   `json:"user"`
	Patience *float64 `json:"patience"` // seconds. This one isn't OpenAI's
}

// stops is one text or a list of them.
type stops []string

func (s *stops) UnmarshalJSON(b []byte) error {
	var one string
	if json.Unmarshal(b, &one) == nil {
		if one != "" {
			*s = stops{one}
		}
		return nil
	}
	return json.Unmarshal(b, (*[]string)(s))
}

func newID() string {
	b := make([]byte, 6)
	rand.Read(b)
	return hex.EncodeToString(b)
}

func (s *Server) chat(w http.ResponseWriter, r *http.Request) {
	var q question
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&q); err != nil {
		refuse(w, http.StatusBadRequest, "invalid_request_error", "I can't read this: %v", err)
		return
	}
	prompt, err := s.Words.Chat(q.Messages)
	if err != nil {
		refuse(w, http.StatusBadRequest, "invalid_request_error", "%v", err)
		return
	}
	ask := engine.Request{ID: newID(), User: q.User, Prompt: prompt, Most: 256, Temperature: 0.2, TopP: 0.9, Patience: s.Patience}
	if key := bearer(r); key != "" {
		h := sha256.Sum256([]byte(key))
		ask.Owner = hex.EncodeToString(h[:])
		if ask.User == "" {
			ask.User = "key " + ask.Owner[:6]
		}
	}
	if ask.User == "" {
		ask.User = "someone"
	}
	ask.Owner += "\x00" + ask.User
	for _, m := range []*int{q.Most, q.Most2} {
		if m != nil {
			ask.Most = *m
		}
	}
	if q.Temperature != nil {
		ask.Temperature = *q.Temperature
	}
	if q.TopP != nil {
		ask.TopP = *q.TopP
	}
	if q.Seed != nil {
		ask.Seed = *q.Seed
	} else {
		var b [8]byte
		rand.Read(b[:])
		for _, x := range b {
			ask.Seed = ask.Seed<<8 | uint64(x)
		}
	}
	if q.Patience != nil {
		ask.Patience = time.Duration(*q.Patience * float64(time.Second))
	}
	if ask.Most < 1 || ask.Temperature < 0 || ask.Temperature > 10 || math.IsNaN(ask.Temperature) || ask.TopP <= 0 || ask.TopP > 1 {
		refuse(w, http.StatusBadRequest, "invalid_request_error", "max_tokens, temperature or top_p has an impossible value")
		return
	}
	if room := s.Longest - len(prompt); ask.Most > room && room > 0 && q.Most == nil && q.Most2 == nil {
		ask.Most = room
	}

	// The engine calls Say while everybody waits, so it only puts the token into a channel with enough room.
	tokens := make(chan int, ask.Most+1)
	text := &writer{words: s.Words, stop: q.Stop}
	ask.Say = func(token int) bool {
		tokens <- token
		return text.goesOn(token)
	}
	answer := reply{ID: "chatcmpl-" + ask.ID, Object: "chat.completion", Created: time.Now().Unix(), Model: s.Name}
	var stream *http.ResponseController
	chunk := func(delta map[string]any, finish *string, more func(*reply)) {
		c := answer
		c.Object = "chat.completion.chunk"
		c.Choices = []choice{{Delta: delta, Finish: finish}}
		if more != nil {
			more(&c)
		}
		b, _ := json.Marshal(c)
		fmt.Fprintf(w, "data: %s\n\n", b)
		stream.Flush()
	}
	out := &writer{words: s.Words, stop: q.Stop}
	whole := strings.Builder{}
	give := func(token int) {
		piece := out.add(token)
		if piece == "" {
			return
		}
		whole.WriteString(piece)
		if q.Stream {
			if stream == nil {
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Set("Cache-Control", "no-store")
				w.Header().Set("X-Receipt", "/receipts/"+ask.ID)
				stream = http.NewResponseController(w)
				chunk(map[string]any{"role": "assistant", "content": ""}, nil, nil)
			}
			chunk(map[string]any{"content": piece}, nil, nil)
		}
	}

	type result struct {
		*engine.Receipt
		error
	}
	done := make(chan result, 1)
	go func() {
		c, err := s.Engine.Do(r.Context(), ask)
		done <- result{c, err}
	}()
	var end result
	for wait := true; wait; {
		select {
		case t := <-tokens:
			give(t)
		case end = <-done:
			for len(tokens) > 0 {
				give(<-tokens)
			}
			wait = false
		}
	}
	var busy *engine.ErrBusy
	switch {
	case errors.As(end.error, &busy):
		s.metrics.refused.Add(1)
		w.Header().Set("Retry-After", strconv.Itoa(int(math.Ceil(busy.Retry.Seconds()))))
		refuse(w, http.StatusTooManyRequests, "busy", "%v. Try again in %.0f s", busy, math.Ceil(busy.Retry.Seconds()))
		return
	case errors.Is(end.error, engine.ErrTooLong):
		refuse(w, http.StatusBadRequest, "invalid_request_error", "%d tokens of text and up to %d for the answer are too much for this server", len(prompt), ask.Most)
		return
	case errors.Is(end.error, context.Canceled) || errors.Is(end.error, context.DeadlineExceeded):
		return // nobody listens any more
	}
	s.metrics.add(end.Receipt)
	finish := end.Ended
	use := &usage{Prompt: end.Prompt, Completion: end.Wrote, Total: end.Prompt + end.Wrote}
	use.Details.Cached = end.Remembered
	slip := s.public(end.Receipt, s.isOperator(r))
	if q.Stream {
		if rest := out.rest(); rest != "" || stream == nil {
			out.held = nil
			if stream == nil {
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Set("X-Receipt", "/receipts/"+ask.ID)
				stream = http.NewResponseController(w)
				chunk(map[string]any{"role": "assistant", "content": ""}, nil, nil)
			}
			if rest != "" {
				chunk(map[string]any{"content": rest}, nil, nil)
			}
		}
		chunk(map[string]any{}, &finish, func(c *reply) {
			c.Receipt = slip
			if q.Options.Usage {
				c.Usage = use
			}
		})
		fmt.Fprint(w, "data: [DONE]\n\n")
		stream.Flush()
		return
	}
	whole.WriteString(out.rest())
	answer.Choices = []choice{{Message: map[string]any{"role": "assistant", "content": whole.String()}, Finish: &finish}}
	answer.Usage, answer.Receipt = use, slip
	w.Header().Set("X-Receipt", "/receipts/"+ask.ID)
	send(w, http.StatusOK, answer)
}

type reply struct {
	ID      string          `json:"id"`
	Object  string          `json:"object"`
	Created int64           `json:"created"`
	Model   string          `json:"model"`
	Choices []choice        `json:"choices"`
	Usage   *usage          `json:"usage,omitempty"`
	Receipt *engine.Receipt `json:"receipt,omitempty"`
}

type choice struct {
	Index   int            `json:"index"`
	Message map[string]any `json:"message,omitzero"`
	Delta   map[string]any `json:"delta,omitzero"`
	Finish  *string        `json:"finish_reason"`
}

type usage struct {
	Prompt     int `json:"prompt_tokens"`
	Completion int `json:"completion_tokens"`
	Total      int `json:"total_tokens"`
	Details    struct {
		Cached int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

// writer turns tokens into text. It holds back half characters, and anything that could become one of the stop words.
type writer struct {
	words *tokenizer.Tokenizer
	stop  []string
	held  []byte
	over  bool
}

func (t *writer) goesOn(token int) bool {
	t.add(token)
	return !t.over
}

func (t *writer) add(token int) string {
	if t.over {
		return ""
	}
	t.held = append(t.held, t.words.Bytes(token)...)
	text := string(t.held)
	free := len(text)
	for _, s := range t.stop {
		if s == "" {
			continue
		}
		if i := strings.Index(text, s); i >= 0 {
			t.over, t.held = true, nil
			return text[:i]
		}
		for n := min(len(s)-1, len(text)); n > 0; n-- {
			if strings.HasSuffix(text, s[:n]) {
				free = min(free, len(text)-n)
				break
			}
		}
	}
	for free > 0 && !utf8.ValidString(text[:free]) && len(text)-free < 4 {
		free--
	}
	t.held = []byte(text[free:])
	return text[:free]
}

// rest is what was held back when the answer ends.
func (t *writer) rest() string {
	if t.over {
		return ""
	}
	return strings.ToValidUTF8(string(t.held), "\uFFFD")
}

func (s *Server) models(w http.ResponseWriter, _ *http.Request) {
	send(w, http.StatusOK, map[string]any{"object": "list", "data": []any{map[string]any{"id": s.Name, "object": "model", "owned_by": "receipt-please"}}})
}

// public takes the names of the others out of a receipt, unless the operator asks.
func (s *Server) public(r *engine.Receipt, names bool) *engine.Receipt {
	if names {
		return r
	}
	c := *r
	for _, a := range []*engine.Account{&c.Before, &c.Whole} {
		others := make([]engine.Share, len(a.Others))
		for i, o := range a.Others {
			others[i] = engine.Share{ID: fmt.Sprint("other ", i+1), Seconds: o.Seconds, Why: o.Why}
		}
		a.Others = others
	}
	c.What = nil
	for _, x := range r.What {
		x.ID, x.User = "", ""
		c.What = append(c.What, x)
	}
	return &c
}

func (s *Server) receipt(w http.ResponseWriter, r *http.Request) {
	found := s.Engine.Find(r.PathValue("id"))
	if found == nil {
		refuse(w, http.StatusNotFound, "not_found", "there is no such receipt, or it's too old")
		return
	}
	c := *found
	c.What = s.Engine.WhatIf(c.ID)
	names := s.isOperator(r)
	if strings.Contains(r.Header.Get("Accept"), "application/json") {
		send(w, http.StatusOK, s.public(&c, names))
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	fmt.Fprint(w, c.Text(c.What, names))
}

func (s *Server) receipts(w http.ResponseWriter, _ *http.Request) {
	send(w, http.StatusOK, map[string]any{"receipts": s.Engine.Receipts(100)})
}

func (s *Server) recording(w http.ResponseWriter, _ *http.Request) {
	state := s.Engine.Look()
	send(w, http.StatusOK, map[string]any{"settings": state.Settings, "costs": state.Costs, "recording": s.Engine.Record()})
}

func (s *Server) state(w http.ResponseWriter, _ *http.Request) {
	send(w, http.StatusOK, s.Engine.Look())
}

func (s *Server) settings(w http.ResponseWriter, r *http.Request) {
	now := s.Engine.Look().Settings
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16)).Decode(&now); err != nil || now.Batch < 1 || now.Batch > 4096 ||
		now.Reuse != "own" && now.Reuse != "all" && now.Reuse != "off" {
		refuse(w, http.StatusBadRequest, "invalid_request_error", "I need \"batch\" (1 to 4096), \"fair\" (true or false) or \"reuse\" (own, all or off)")
		return
	}
	s.Engine.Change(now)
	send(w, http.StatusOK, s.Engine.Look().Settings)
}
