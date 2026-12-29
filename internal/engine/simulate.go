package engine

import (
	"cmp"
	"maps"
	"slices"
	"time"
)

// Arrival is a request in a recording. It has no text, only what a simulation needs.
type Arrival struct {
	ID     string   `json:"id"`
	User   string   `json:"user"`
	At     float64  `json:"at"`     // seconds
	Length int      `json:"length"` // tokens in the prompt
	Most   int      `json:"most"`   // tokens that it was allowed to write
	Wrote  int      `json:"wrote"`  // tokens that it did write
	Names  []uint64 `json:"names,omitempty"`
}

// Recording is what happened since the server was last idle.
type Recording struct {
	Remembered []uint64  `json:"remembered,omitempty"` // pages that were in memory at the start, the oldest first
	Arrivals   []Arrival `json:"arrivals"`
}

// Outcome is what became of a request.
type Outcome struct {
	Arrival
	First         float64 `json:"first"` // seconds from its arrival to the first word
	Total         float64 `json:"total"` // and to the last one
	Reused        int
	Before, After Account
}

// Simulate plays a recording with other settings, or without some of the requests. It takes milliseconds, because nothing is really read
// or written. If it's only about the times, quick is much quicker, because it doesn't keep books.
func Simulate(s Settings, c Costs, longest int, r Recording, quick bool) []Outcome {
	return simulate(s, c, longest, r, quick, nil)
}

// Film is a simulation that also shows each step, and writes real receipts.
func Film(s Settings, c Costs, longest int, r Recording) ([]Step, []*Receipt) {
	var steps []Step
	var list []*Receipt
	for _, o := range simulate(s, c, longest, r, false, func(x Step) { steps = append(steps, x) }) {
		list = append(list, &Receipt{ID: o.ID, User: o.User, Arrived: time.UnixMilli(int64(o.At * 1000)), At: o.At, Ended: "stop", Prompt: o.Length, Remembered: o.Reused,
			Wrote: o.Wrote, First: o.First, Total: o.Total, Before: o.Before.plus(&Account{}), Whole: o.Before.plus(&o.After), What: whatIf(r, s, c, longest, o.ID)})
	}
	return steps, list
}

func simulate(s Settings, c Costs, longest int, r Recording, quick bool, watch func(Step)) []Outcome {
	list := slices.Clone(r.Arrivals)
	slices.SortStableFunc(list, func(a, b Arrival) int { return cmp.Compare(a.At, b.At) })
	p := NewPlanner(s, &c, longest, nil)
	p.quick, p.watch = quick, watch
	for i, name := range r.Remembered {
		if s.Reuse != "off" && i < len(p.pages) {
			g := p.pages[i]
			g.name, g.last = name, i-len(r.Remembered)
			p.known[name] = g
		}
	}
	var out []Outcome
	p.play(0, list, func(o Outcome) bool {
		out = append(out, o)
		return true
	})
	return out
}

// play runs the planner with a formula instead of a model, until everybody has got their answer or done says stop.
func (p *Planner) play(now float64, list []Arrival, done func(Outcome) bool) {
	at := map[*Job]Arrival{}
	for _, j := range slices.Concat(p.Running, p.Waiting) { // these were here already. They may write as much as they are allowed to
		at[j] = Arrival{ID: j.ID, User: j.User, Wrote: j.Most}
	}
	come := func(until float64) {
		for len(list) > 0 && list[0].At <= until {
			a := list[0]
			list = list[1:]
			j := &Job{ID: a.ID, User: a.User, Length: a.Length, Most: max(a.Most, a.Wrote), Names: a.Names}
			if a.Wrote > 0 && p.Fits(j) {
				p.Add(j, a.At)
				at[j] = a
			}
		}
	}
	for len(list) > 0 || len(p.Waiting)+len(p.Running) > 0 {
		if len(p.Waiting)+len(p.Running) == 0 {
			now = max(now, list[0].At)
		}
		come(now)
		parts := p.Plan()
		if len(parts) == 0 {
			continue
		}
		end := now + p.Costs.Step(parts)
		if p.watch != nil {
			p.watch(p.report(parts, now, end))
		}
		come(end) // whoever comes during a step has to wait for its end
		p.Done(parts, now, end)
		now = end
		for _, x := range parts {
			if a := at[x.Job]; x.Asks && x.Wrote >= a.Wrote {
				p.Leave(x.Job, now)
				b := &x.Job.book
				if !done(Outcome{a, b.first - b.arrived, b.end - b.arrived, x.Reused, b.before, b.after}) {
					return
				}
				delete(at, x.Job)
			}
		}
	}
}

// copy makes a planner that can play the future without touching the real one.
func (p *Planner) copy() *Planner {
	c, costs := *p, *p.Costs
	c.quick, c.watch, c.Costs, c.known, c.served = true, nil, &costs, map[uint64]*page{}, maps.Clone(p.served)
	twin := map[*page]*page{}
	c.pages = nil
	for _, g := range p.pages {
		n := &page{users: g.users, name: g.name, last: g.last}
		twin[g] = n
		c.pages = append(c.pages, n)
		if p.known[g.name] == g {
			c.known[g.name] = n
		}
	}
	jobs := func(list []*Job) (out []*Job) {
		for _, j := range list {
			n := &Job{ID: j.ID, User: j.User, Length: j.Length, Most: j.Most, Names: j.Names, Read: j.Read, Wrote: j.Wrote, number: j.number}
			for _, g := range j.pages {
				n.pages = append(n.pages, twin[g])
			}
			out = append(out, n)
		}
		return out
	}
	c.Waiting, c.Running = jobs(p.Waiting), jobs(p.Running)
	return &c
}

// Forecast says how long a job would have to wait for its first word if it came at a certain time from now on.
func (p *Planner) Forecast(j *Job, now, at float64) float64 {
	first := 0.0
	p.copy().play(now, []Arrival{{ID: j.ID, User: j.User, At: at, Length: j.Length, Most: j.Most, Wrote: 1, Names: j.Names}}, func(o Outcome) bool {
		if o.Arrival.Length == 0 {
			return true
		}
		first = o.First
		return false
	})
	return first
}
