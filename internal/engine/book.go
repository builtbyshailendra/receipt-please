package engine

import (
	"cmp"
	"slices"
)

// Why somebody had to wait for somebody else.
const (
	Turn   = "turn"   // the step was full with the other's tokens
	Memory = "memory" // the other held the memory
	Line   = "line"   // the other stood in front, and there was no room for it
	Shared = "shared" // both were worked on in the same step, which made the step longer
)

// Share is the time that one other request cost.
type Share struct {
	ID      string             `json:"id"`
	User    string             `json:"user"`
	Seconds float64            `json:"seconds"`
	Why     map[string]float64 `json:"why"`
}

// Account says where a stretch of time went. The numbers add up to exactly that time.
type Account struct {
	Reading float64 `json:"reading"` // what reading the prompt would have taken alone
	Writing float64 `json:"writing"` // what writing the answer would have taken alone
	Server  float64 `json:"server"`  // the server was busy with itself
	Others  []Share `json:"others"`
}

func (a *Account) blame(j *Job, why string, seconds float64) {
	i := slices.IndexFunc(a.Others, func(s Share) bool { return s.ID == j.ID })
	if i < 0 {
		i = len(a.Others)
		a.Others = append(a.Others, Share{ID: j.ID, User: j.User, Why: map[string]float64{}})
	}
	a.Others[i].Seconds += seconds
	a.Others[i].Why[why] += seconds
}

// Waited is the time that all others cost together.
func (a *Account) Waited() float64 {
	t := 0.0
	for _, s := range a.Others {
		t += s.Seconds
	}
	return t
}

// Sum is the whole time.
func (a *Account) Sum() float64 { return a.Reading + a.Writing + a.Server + a.Waited() }

func (a *Account) plus(b *Account) Account {
	c := Account{Reading: a.Reading + b.Reading, Writing: a.Writing + b.Writing, Server: a.Server + b.Server}
	for _, l := range [][]Share{a.Others, b.Others} {
		for _, s := range l {
			for why, t := range s.Why {
				c.blame(&Job{ID: s.ID, User: s.User}, why, t)
			}
		}
	}
	slices.SortFunc(c.Others, func(x, y Share) int { return cmp.Or(cmp.Compare(y.Seconds, x.Seconds), cmp.Compare(x.ID, y.ID)) })
	return c
}

// book is the account of one job, while it's here.
type book struct {
	arrived, first, end float64
	until               float64 // everything before this moment is written down
	before, after       Account // before the first word, and after it
}

func (b *book) begin(now float64) { b.arrived, b.until = now, now }

func (b *book) page() *Account {
	if b.first > 0 {
		return &b.after
	}
	return &b.before
}

func (b *book) finish(now float64) {
	b.page().Server += max(0, now-b.until)
	b.until, b.end = now, now
}

// keepBooks splits the time of one step among those who were there.
func (p *Planner) keepBooks(parts []Part, start, end float64) {
	total := p.Costs.Step(parts)
	extra := total - p.Costs.Base // what the tokens cost
	if total <= 0 || extra <= 0 { // no formula yet
		total, extra = float64(len(parts)), float64(len(parts))
	}
	cost := func(x Part) float64 {
		if c := p.Costs.Of(x); p.Costs.Token > 0 {
			return c
		}
		return 1
	}
	held := 0
	for _, j := range p.Running {
		held += len(j.pages)
	}
	mine := map[*Job]Part{}
	for _, x := range parts {
		mine[x.Job] = x
	}
	for _, list := range [][]*Job{p.Running, p.Waiting} {
		for _, j := range list {
			b := &j.book
			a := b.page()
			if b.until < start {
				a.Server += start - b.until
				b.until = start
			}
			took := end - b.until
			b.until = end
			if took <= 0 {
				continue
			}
			x, here := mine[j]
			switch {
			case here:
				own := took * (total - extra + cost(x)) / total
				if x.From < j.Length {
					a.Reading += own
				} else {
					a.Writing += own
				}
				for _, o := range parts {
					if o.Job != j {
						a.blame(o.Job, Shared, took*cost(o)/total)
					}
				}
			case len(j.pages) > 0 || b.arrived > start: // it's in, or it came in the middle of the step
				for _, o := range parts {
					a.blame(o.Job, Turn, took*cost(o)/extra)
				}
			default:
				if front := p.Waiting[0]; front != j && len(p.Running) < p.Batch {
					if _, ok := p.room(j); ok {
						a.blame(front, Line, took)
						continue
					}
				}
				for _, o := range p.Running {
					a.blame(o, Memory, took*float64(len(o.pages))/float64(held))
				}
			}
		}
	}
}
