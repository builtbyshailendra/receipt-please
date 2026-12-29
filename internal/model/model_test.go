package model

import (
	"testing"

	"github.com/builtbyshailendra/receipt-please/internal/gguf"
	"github.com/builtbyshailendra/receipt-please/internal/tiny"
)

func small(t testing.TB, processors int) *Model {
	t.Helper()
	f, err := gguf.Read(tiny.File())
	if err != nil {
		t.Fatal(err)
	}
	m, err := New(f, processors)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func pages(m *Model, tokens int) (list []*Page) {
	for range pagesFor(tokens) {
		list = append(list, m.NewPage())
	}
	return list
}

// However the tokens are cut into steps, whoever else is in them, and however many processors work on it, a text has to give the same scores,
// bit for bit. Otherwise the same question could get different answers when the server is busy.
func TestCuttingDoesNotMatter(t *testing.T) {
	text := make([]int, 150)
	for i := range text {
		text[i] = 3 + i*i%250
	}
	read := func(m *Model, step int, company bool) [][]float32 {
		var all [][]float32
		mine, other := pages(m, len(text)), pages(m, tiny.Longest)
		for from := 0; from < len(text); from += step {
			var rows []Row
			if company {
				for i := range 5 {
					rows = append(rows, Row{Token: 7 + i, At: (from/step*5 + i) % 500, Pages: other, Want: i == 2})
				}
			}
			for i, token := range text[from:min(from+step, len(text))] {
				rows = append(rows, Row{Token: token, At: from + i, Pages: mine, Want: true})
			}
			scores := m.Step(rows)
			if company {
				scores = scores[1:]
			}
			for _, s := range scores {
				all = append(all, append([]float32{}, s...))
			}
		}
		return all
	}
	want := read(small(t, 1), 1, false)
	for _, processors := range []int{1, 2, 3} {
		m := small(t, processors)
		for _, step := range []int{1, 7, 32, 150} {
			got := read(m, step, step < 32)
			for i := range want {
				near(t, "in steps", got[i], want[i], 0)
			}
		}
	}
}

func TestATextChangesWhatFollows(t *testing.T) {
	m := small(t, 1)
	ask := func(first int) []float32 {
		p := pages(m, 2)
		return m.Step([]Row{{Token: first, At: 0, Pages: p}, {Token: 9, At: 1, Pages: p, Want: true}})[0]
	}
	a := append([]float32{}, ask(5)...)
	b := ask(6)
	for i := range a {
		if d := a[i] - b[i]; d > 0.01 || d < -0.01 {
			return
		}
	}
	t.Error("the model doesn't look back at what came before")
}

func TestBrokenFiles(t *testing.T) {
	good := tiny.File()
	for _, n := range []int{0, 3, 20, 500, 5000, len(good) / 2, len(good) - 40} {
		if f, err := gguf.Read(good[:n]); err == nil {
			if _, err = New(f, 1); err == nil {
				t.Errorf("a file that was cut off after %d of %d bytes was taken as good", n, len(good))
			}
		}
	}
	for i := 0; i < 3000; i++ { // broken bytes may give an error or nonsense, but no crash while reading
		bad := append([]byte{}, good...)
		bad[(i*7919)%6000] ^= byte(1 + i%255)
		gguf.Read(bad)
	}
}
