package engine

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/builtbyshailendra/receipt-please/internal/model"
)

// slowModel takes as long as the formula says. After token n it always wants to say token n+1.
type slowModel struct{ steps int }

func (*slowModel) NewPage() *model.Page { return nil }

func (m *slowModel) Step(rows []model.Row) [][]float32 {
	m.steps++
	t := costs.Base
	var out [][]float32
	for _, r := range rows {
		t += costs.Token + costs.Look*float64(r.At+1)
		if r.Want {
			t += costs.Ask
			s := make([]float32, 100)
			s[(r.Token+1)%100] = 9
			out = append(out, s)
		}
	}
	time.Sleep(seconds(t))
	return out
}

// world runs a test in a bubble where time only passes when everybody sleeps.
func world(t *testing.T, s Settings, f func(t *testing.T, e *Engine)) {
	synctest.Test(t, func(t *testing.T) {
		e := New(&slowModel{}, 8192, 99, s)
		e.Warm()
		ctx, stop := context.WithCancel(t.Context())
		go e.Run(ctx)
		f(t, e)
		stop()
		synctest.Wait()
	})
}

func prompt(n, last int) []int {
	p := make([]int, n)
	p[n-1] = last
	return p
}

func ask(e *Engine, id, user string, length, most int) *Receipt {
	r, err := e.Do(context.Background(), Request{ID: id, User: user, Owner: user, Prompt: prompt(length, 10), Most: most, Say: func(int) bool { return true }})
	if err != nil {
		panic(err)
	}
	return r
}

func TestAnswers(t *testing.T) {
	world(t, usual, func(t *testing.T, e *Engine) {
		var got []int
		say := func(n int) bool { got = append(got, n); return true }
		r, err := e.Do(t.Context(), Request{ID: "a", User: "ann", Owner: "ann", Prompt: prompt(40, 90), Most: 50, Say: say})
		if err != nil || r.Ended != "stop" || fmt.Sprint(got) != "[91 92 93 94 95 96 97 98]" || r.Wrote != 9 {
			t.Errorf("%v %v %+v", err, got, r)
		}
		got = nil
		if r, _ = e.Do(t.Context(), Request{ID: "b", User: "ann", Owner: "ann", Prompt: prompt(40, 10), Most: 3, Say: say}); r.Ended != "length" || len(got) != 3 || r.Remembered != 32 {
			t.Errorf("%v %+v", got, r)
		}
		if _, err = e.Do(t.Context(), Request{ID: "c", User: "ann", Prompt: prompt(4000, 10), Most: 300, Say: say}); err != ErrTooLong {
			t.Error(err)
		}
	})
}

func TestReceiptsAreExact(t *testing.T) {
	world(t, usual, func(t *testing.T, e *Engine) {
		var wg sync.WaitGroup
		for i, a := range traffic(4, 40, 0.3) {
			wg.Go(func() {
				time.Sleep(seconds(a.At))
				before := time.Now()
				r := ask(e, fmt.Sprint(i), a.User, a.Length, a.Wrote)
				if took := time.Since(before).Seconds(); math.Abs(took-r.Total) > 1e-6 || math.Abs(r.Whole.Sum()-r.Total) > 1e-6 || math.Abs(r.Before.Sum()-r.First) > 1e-6 {
					t.Errorf("request %d took %v s. The receipt says %v s, and its lines add up to %v s", i, took, r.Total, r.Whole.Sum())
				}
			})
		}
		wg.Wait()
	})
}

// The same traffic, once with the real loop and once as a simulation, has to take the same time.
func TestSimulationMatchesTheLoop(t *testing.T) {
	list := traffic(5, 40, 0.3)
	real := map[string]*Receipt{}
	world(t, usual, func(_ *testing.T, e *Engine) {
		var wg sync.WaitGroup
		var mu sync.Mutex
		for _, a := range list {
			wg.Go(func() {
				time.Sleep(seconds(a.At))
				r := ask(e, a.ID, a.User, a.Length, a.Wrote)
				mu.Lock()
				real[a.ID] = r
				mu.Unlock()
			})
		}
		wg.Wait()
	})
	for i := range list {
		list[i].Most, list[i].Names = list[i].Wrote, Names(list[i].User, prompt(list[i].Length, 10))
	}
	for _, o := range Simulate(usual, costs, 8192, Recording{Arrivals: list}, true) {
		if r := real[o.ID]; math.Abs(r.Total-o.Total) > 0.02*r.Total+0.01 {
			t.Errorf("request %s took %.3f s, and in the simulation %.3f s", o.ID, r.Total, o.Total)
		}
	}
}

func TestWhatIfFindsTheCulprit(t *testing.T) {
	world(t, usual, func(t *testing.T, e *Engine) {
		var wg sync.WaitGroup
		wg.Go(func() { ask(e, "document", "ann", 2000, 5) })
		time.Sleep(50 * time.Millisecond)
		wg.Go(func() { ask(e, "chat", "cat", 50, 5) })
		time.Sleep(50 * time.Millisecond)
		r := ask(e, "question", "ben", 30, 10)
		wg.Wait()
		what := e.WhatIf("question")
		if len(what) == 0 || what[0].If != "without" || what[0].ID != "document" || what[0].Total < 0.8*r.Total {
			t.Fatalf("%+v", what)
		}
		found := false
		for _, w := range what {
			found = found || w.If == "fair turns" && w.First > 0.7*r.First
		}
		if !found {
			t.Errorf("fair turns would have helped a lot, but the receipt doesn't say so: %+v", what)
		}
		t.Log("\n" + r.Text(what, true))
	})
}

func TestLeaving(t *testing.T) {
	world(t, Settings{Memory: 1024, Batch: 64, Reuse: "own"}, func(t *testing.T, e *Engine) {
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		go func() {
			r, err := e.Do(ctx, Request{ID: "gone", User: "ann", Prompt: prompt(100, 10), Most: 900, Say: func(int) bool { return true }})
			if !errors.Is(err, context.DeadlineExceeded) || r.Ended != "left" {
				t.Errorf("%v %+v", err, r)
			}
		}()
		time.Sleep(100 * time.Millisecond)
		r := ask(e, "next", "ben", 100, 5) // needs the memory that the other one holds
		if r.First < 0.9 || r.First > 1.5 {
			t.Errorf("it got its first word after %v s, but the memory was free after 0.9 s", r.First)
		}
		if s := e.Look(); s.Used != 0 || s.Running+s.Waiting != 0 {
			t.Errorf("%+v", s)
		}
	})
}

func TestPatience(t *testing.T) {
	world(t, usual, func(t *testing.T, e *Engine) {
		var wg sync.WaitGroup
		wg.Go(func() { ask(e, "document", "ann", 2000, 5) })
		time.Sleep(50 * time.Millisecond)
		hurry := Request{ID: "q", User: "ben", Prompt: prompt(30, 10), Most: 5, Patience: time.Second, Say: func(int) bool { return true }}
		_, err := e.Do(t.Context(), hurry)
		var busy *ErrBusy
		if !errors.As(err, &busy) || busy.Wait < 5*time.Second || busy.Retry < 4*time.Second {
			t.Fatalf("%v", err)
		}
		time.Sleep(busy.Retry)
		if r, err := e.Do(t.Context(), hurry); err != nil || r.First > 1.1 {
			t.Errorf("it came back when it was told to, and got %v, %+v", err, r)
		}
		wg.Wait()
	})
}

func TestTheSameSeedGivesTheSameAnswer(t *testing.T) {
	world(t, usual, func(t *testing.T, e *Engine) {
		answer := func(seed uint64) string {
			var got []int
			e.Do(t.Context(), Request{ID: fmt.Sprint(seed), User: "a", Prompt: prompt(5, 10), Most: 20, Temperature: 5, TopP: 0.99, Seed: seed,
				Say: func(n int) bool { got = append(got, n); return true }})
			return fmt.Sprint(got)
		}
		first, again, other := answer(1), answer(1), answer(2)
		if first != again || first == other {
			t.Error(first, again, other)
		}
	})
}
