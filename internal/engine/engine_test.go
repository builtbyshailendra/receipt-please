package engine

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

var costs = Costs{Base: 0.006, Token: 0.003, Look: 1e-6, Ask: 0.002}

// traffic makes up requests of a few users. Some send long documents, others just chat.
func traffic(seed uint64, n int, every float64) []Arrival {
	r := rand.New(rand.NewPCG(seed, 1))
	var list []Arrival
	at := 0.0
	for i := range n {
		at += r.ExpFloat64() * every
		a := Arrival{ID: fmt.Sprint(i), User: fmt.Sprint("user", r.IntN(4)), At: at, Length: 20 + r.IntN(150), Wrote: 5 + r.IntN(80)}
		if a.User == "user0" {
			a.Length = 500 + r.IntN(1000)
		}
		a.Most = a.Wrote + r.IntN(40)
		list = append(list, a)
	}
	return list
}

var usual = Settings{Memory: 4096, Batch: 64, Reuse: "own"}

func TestBooksAddUp(t *testing.T) {
	for seed := range uint64(12) {
		list := traffic(seed, 60, 0.4)
		for _, s := range []Settings{usual, {Memory: 2048, Batch: 32, Fair: true, Reuse: "off"}, {Memory: 2048, Batch: 8, Reuse: "own"}} {
			out := Simulate(s, costs, 8192, Recording{Arrivals: list}, false)
			if len(out) != len(list) {
				t.Fatalf("%d requests came in, %d were answered", len(list), len(out))
			}
			for _, o := range out {
				whole := o.Before.plus(&o.After)
				if math.Abs(o.Before.Sum()-o.First) > 1e-9 || math.Abs(whole.Sum()-o.Total) > 1e-9 {
					t.Fatalf("request %s took %v s, but its receipt adds up to %v s", o.ID, o.Total, whole.Sum())
				}
				if o.First <= 0 || o.Total < o.First || whole.Server > 1e-9 {
					t.Fatalf("%+v", o)
				}
			}
		}
	}
}

func TestAloneNobodyIsBlamed(t *testing.T) {
	o := Simulate(usual, costs, 8192, Recording{Arrivals: []Arrival{{ID: "a", User: "u", At: 5, Length: 300, Wrote: 10}}}, false)[0]
	if len(o.Before.Others)+len(o.After.Others) != 0 {
		t.Errorf("%+v", o)
	}
	// 300 tokens in steps of 64 need 5 steps, and then 9 more words follow the first
	want := 5*costs.Base + 300*costs.Token + 300*301/2*costs.Look + costs.Ask
	if math.Abs(o.First-want) > 1e-9 {
		t.Errorf("the first word took %v s and not %v s", o.First, want)
	}
}

func TestALongDocumentIsToBlame(t *testing.T) {
	list := []Arrival{{ID: "document", User: "ann", At: 0, Length: 2000, Wrote: 5}, {ID: "question", User: "ben", At: 0.01, Length: 20, Wrote: 5}}
	first := Simulate(usual, costs, 8192, Recording{Arrivals: list}, false)
	fair := usual
	fair.Fair = true
	other := Simulate(fair, costs, 8192, Recording{Arrivals: list}, false)
	find := func(l []Outcome, id string) Outcome {
		return l[slices.IndexFunc(l, func(o Outcome) bool { return o.ID == id })]
	}
	q := find(first, "question")
	if q.First < 5 || q.Before.Waited() < 0.9*q.First || q.Before.Others[0].ID != "document" {
		t.Errorf("%+v", q)
	}
	if f := find(other, "question"); f.First > 1 {
		t.Errorf("even when everybody gets a fair share, the question had to wait %v s", f.First)
	}
}

func TestMemoryAndLine(t *testing.T) {
	list := []Arrival{
		{ID: "holder", User: "a", At: 0, Length: 100, Wrote: 50, Most: 700}, // keeps 25 of 32 pages
		{ID: "big", User: "b", At: 0.5, Length: 500, Wrote: 5},              // needs 16
		{ID: "small", User: "c", At: 0.6, Length: 40, Wrote: 5},             // would fit, but stands behind the big one
	}
	for _, o := range Simulate(Settings{Memory: 1024, Batch: 64, Reuse: "off"}, costs, 8192, Recording{Arrivals: list}, false) {
		why := map[string]string{}
		for _, s := range o.Before.Others {
			for w, x := range s.Why {
				if x > 0.05 {
					why[w] = s.ID
				}
			}
		}
		if o.ID == "big" && why[Memory] != "holder" || o.ID == "small" && why[Line] != "big" {
			t.Errorf("%s: %v", o.ID, why)
		}
	}
}

func TestReuse(t *testing.T) {
	text := make([]int, 320)
	for i := range text {
		text[i] = i * 7
	}
	a := Arrival{ID: "1", User: "ann", Length: 320, Wrote: 40, Names: Names("ann", append(slices.Clone(text), make([]int, 40)...))}
	again := Arrival{ID: "2", User: "ann", At: 10, Length: 370, Wrote: 5, Names: Names("ann", append(append(slices.Clone(text), make([]int, 40)...), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10))}
	stranger := Arrival{ID: "3", User: "ben", At: 20, Length: 320, Wrote: 5, Names: Names("ben", text)}
	p := map[string]float64{}
	for _, o := range Simulate(usual, costs, 8192, Recording{Arrivals: []Arrival{a, again, stranger}}, true) {
		p[o.ID] = o.First
	}
	if p["2"] > p["1"]/5 {
		t.Errorf("the second message of a conversation took %v s, although the first (%v s) was still in memory", p["2"], p["1"])
	}
	if math.Abs(p["3"]-p["1"]) > 1e-9 {
		t.Errorf("a stranger got an answer after %v s instead of %v s. So he can find out what others have asked", p["3"], p["1"])
	}
}

func TestCostsAreLearned(t *testing.T) {
	var c Costs
	for i := range 400 {
		parts := []Part{{Job: &Job{Length: 5000}, Tokens: 1 + i%60, From: i * 7 % 1500, Asks: i%3 == 0}}
		for range i % 5 {
			parts = append(parts, Part{Job: &Job{}, Tokens: 1, From: i * 3 % 900, Asks: true})
		}
		c.Learn(parts, costs.Step(parts)*(1+0.05*math.Sin(float64(i))))
	}
	for _, x := range [][2]float64{{c.Base, costs.Base}, {c.Token, costs.Token}, {c.Look, costs.Look}, {c.Ask, costs.Ask}} {
		if math.Abs(x[0]/x[1]-1) > 0.15 {
			t.Errorf("%+v", c)
			break
		}
	}
}

func TestFilm(t *testing.T) {
	list := traffic(8, 40, 0.4)
	steps, receipts := Film(usual, costs, 8192, Recording{Arrivals: list})
	if len(receipts) != len(list) || len(steps) == 0 {
		t.Fatal(len(receipts), len(steps))
	}
	for i, s := range steps {
		if i > 0 && s.Start < steps[i-1].End-1e-9 || len(s.Parts) == 0 {
			t.Fatalf("step %d: %+v", i, s)
		}
	}
	for _, r := range receipts { // whoever waited gets some advice, and asking for one doesn't change the others
		if r.Whole.Waited() > 0.5*r.Total && len(r.What) == 0 {
			t.Errorf("request %s waited %.1f of %.1f s, and its receipt doesn't say what would have helped", r.ID, r.Whole.Waited(), r.Total)
		}
	}
}
