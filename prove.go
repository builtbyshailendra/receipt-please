package main

import (
	"cmp"
	"context"
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/builtbyshailendra/receipt-please/internal/engine"
)

// prove checks what the receipts say. It plays pieces of real traffic on the real model. Then it takes out a request that was blamed a lot,
// plays the same piece again, and looks how much faster everybody else really got. Computers aren't equally fast all the time, so each
// piece is played three times, and the middle one counts.
//
// The recorded requests were for a big model on big machines. So they are made shorter here, and come at a pace that keeps this computer
// busy for about three quarters of the time. The recording doesn't say who sent what, so the requests are given to five users in turn.
func prove(e *engine.Engine, words, longest int, in io.Reader, out io.Writer) error {
	const piece, pieces, accused, times, shorter, load = 40, 8, 2, 3, 8, 0.75
	table, err := csv.NewReader(in).ReadAll()
	if err != nil {
		return err
	}
	var all []engine.Arrival
	for _, r := range table[1:] {
		at, err1 := strconv.ParseFloat(r[0], 64)
		prompt, err2 := strconv.Atoi(r[1])
		answer, err3 := strconv.Atoi(r[2])
		if err := cmp.Or(err1, err2, err3); err != nil {
			return err
		}
		n := max(1, answer/shorter)
		all = append(all, engine.Arrival{At: at, Length: max(1, prompt/shorter), Wrote: n, Most: n})
	}

	played := uint64(0)
	play := func(list []engine.Arrival) map[string]*engine.Receipt {
		played++ // each time with other texts, because the server remembers what it has read
		got := map[string]*engine.Receipt{}
		var mu sync.Mutex
		var wg sync.WaitGroup
		start := time.Now()
		for i, a := range list {
			wg.Go(func() {
				r := rand.New(rand.NewPCG(uint64(i), played))
				text := make([]int, a.Length)
				for i := range text {
					text[i] = 100 + r.IntN(words-100)
				}
				time.Sleep(time.Until(start.Add(time.Duration(a.At * float64(time.Second)))))
				slip, err := e.Do(context.Background(), engine.Request{ID: a.ID, User: a.User, Prompt: text, Most: a.Most, Fixed: true, Say: func(int) bool { return true }})
				if err != nil {
					panic(err)
				}
				mu.Lock()
				got[a.ID] = slip
				mu.Unlock()
			})
		}
		wg.Wait()
		return got
	}

	// middle plays a list several times and returns the middle time of each request.
	middle := func(list []engine.Arrival) (map[string]float64, []map[string]*engine.Receipt) {
		var runs []map[string]*engine.Receipt
		for range times {
			runs = append(runs, play(list))
		}
		total := map[string]float64{}
		for _, a := range list {
			var l []float64
			for _, r := range runs {
				l = append(l, r[a.ID].Total)
			}
			slices.Sort(l)
			total[a.ID] = l[times/2]
		}
		return total, runs
	}

	var replay, simple, noise, none, model, whole []float64
	for p := range pieces {
		list := slices.Clone(all[p*piece%len(all):][:piece])
		look := e.Look()
		work := 0.0
		for i := range list {
			a := &list[i]
			a.ID, a.User = fmt.Sprintf("%d-%d", p, i), fmt.Sprint("user ", i%5+1)
			alone := engine.Simulate(look.Settings, look.Costs, longest, engine.Recording{Arrivals: []engine.Arrival{*a}}, true)[0].Total
			work += alone / 2 // two or more usually share a step
		}
		first, span := list[0].At, list[len(list)-1].At-list[0].At
		for i := range list {
			list[i].At = (list[i].At - first) / span * work / load
		}

		before, runs := middle(list)
		base := runs[times-1]
		look = e.Look()
		var rec engine.Recording
		for _, a := range list {
			a.At = base[a.ID].Arrived.Sub(base[list[0].ID].Arrived).Seconds()
			rec.Arrivals = append(rec.Arrivals, a)
		}
		simulate := func(without string) map[string]float64 {
			r := engine.Recording{Arrivals: slices.DeleteFunc(slices.Clone(rec.Arrivals), func(a engine.Arrival) bool { return a.ID == without })}
			total := map[string]float64{}
			for _, o := range engine.Simulate(look.Settings, look.Costs, longest, r, true) {
				total[o.ID] = o.Total
			}
			return total
		}
		now := simulate("")
		for id, t := range now {
			model = append(model, math.Abs(t-before[id]))
			whole = append(whole, before[id])
		}
		type suspect struct {
			id   string
			cost float64
			then map[string]float64
		}
		var suspects []suspect
		for _, a := range list {
			s := suspect{id: a.ID, then: simulate(a.ID)}
			for id, t := range s.then {
				s.cost += now[id] - t
			}
			suspects = append(suspects, s)
		}
		slices.SortFunc(suspects, func(a, b suspect) int { return cmp.Compare(b.cost, a.cost) })
		for id, r := range base { // nothing changed between these two. That's how much the same traffic differs by itself
			noise = append(noise, math.Abs(r.Total-runs[0][id].Total))
		}
		for _, s := range suspects[:accused] {
			after, _ := middle(slices.DeleteFunc(slices.Clone(list), func(a engine.Arrival) bool { return a.ID == s.id }))
			for id, t := range after {
				saved := before[id] - t
				said := now[id] - s.then[id]
				share := 0.0
				for _, o := range base[id].Whole.Others {
					if o.ID == s.id {
						share = o.Seconds
					}
				}
				if max(saved, said, share) < 0.2 { // it made no difference, and nobody said so
					continue
				}
				replay = append(replay, math.Abs(said-saved))
				simple = append(simple, math.Abs(share-saved))
				none = append(none, math.Abs(saved))
				fmt.Fprintf(out, "%s without %s: %.2f s faster. Played in the head: %.2f s. By who was on: %.2f s\n", id, s.id, saved, said, share)
			}
		}
		fmt.Fprintf(out, "piece %d of %d: %s\n\n", p+1, pieces, summary(replay, simple, noise, none, model, whole))
	}
	return nil
}

func summary(replay, simple, noise, none, model, whole []float64) string {
	at := func(l []float64, q float64) float64 {
		if len(l) == 0 {
			return 0
		}
		l = slices.Clone(l)
		slices.Sort(l)
		return l[int(q*float64(len(l)-1))]
	}
	return fmt.Sprintf(`the same traffic, played in the head: off by %.2f s in the middle, of %.2f s
%d requests that got faster, or were said to
  difference in the middle:       %.2f s
  the receipts were off by:       %.2f s in the middle, %.2f s for nine of ten
  who was on the machine:         %.2f s in the middle, %.2f s for nine of ten
  the same traffic, played twice: %.2f s in the middle, %.2f s for nine of ten`, at(model, 0.5), at(whole, 0.5), len(replay), at(none, 0.5), at(replay, 0.5), at(replay, 0.9),
		at(simple, 0.5), at(simple, 0.9), at(noise, 0.5), at(noise, 0.9))
}
