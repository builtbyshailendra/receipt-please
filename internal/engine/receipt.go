package engine

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
	"time"
)

// Receipt says where the time of one request went.
type Receipt struct {
	ID         string    `json:"id"`
	User       string    `json:"user"`
	Arrived    time.Time `json:"arrived"`
	At         float64   `json:"at"`    // the same in seconds since the server started
	Ended      string    `json:"ended"` // stop, length or left
	Prompt     int       `json:"prompt_tokens"`
	Remembered int       `json:"remembered_tokens"`
	Wrote      int       `json:"written_tokens"`
	First      float64   `json:"first_word_seconds"`
	Total      float64   `json:"total_seconds"`
	Before     Account   `json:"until_first_word"`
	Whole      Account   `json:"whole"`
	What       []What    `json:"what_if,omitempty"`
}

// What is something that would have made a difference. It's worked out by playing the same traffic again without it.
type What struct {
	If     string  `json:"if"`             // "without", "fair turns", "first come, first served", "twice the memory", "smaller steps" or "alone"
	ID     string  `json:"id,omitempty"`   // for "without": whose request
	User   string  `json:"user,omitempty"` // and who that was
	Prompt int     `json:"prompt_tokens,omitempty"`
	Wrote  int     `json:"written_tokens,omitempty"`
	First  float64 `json:"first_word_seconds_saved"`
	Total  float64 `json:"total_seconds_saved"`
}

func (e *Engine) receipt(j *Job, why string) *Receipt {
	b := &j.book
	c := &Receipt{ID: j.ID, User: j.User, Arrived: e.Time(b.arrived), At: b.arrived, Ended: why, Prompt: j.Length, Remembered: j.Reused, Wrote: j.Wrote,
		Total: b.end - b.arrived, Before: b.before.plus(&Account{}), Whole: b.before.plus(&b.after)}
	if b.first > 0 {
		c.First = b.first - b.arrived
	}
	return c
}

// Receipts returns the latest receipts, the newest first.
func (e *Engine) Receipts(most int) []*Receipt {
	e.mu.Lock()
	defer e.mu.Unlock()
	list := slices.Clone(e.done[max(0, len(e.done)-most):])
	slices.Reverse(list)
	return list
}

// Find returns one receipt, or nil.
func (e *Engine) Find(id string) *Receipt {
	e.mu.Lock()
	defer e.mu.Unlock()
	i := slices.IndexFunc(e.done, func(r *Receipt) bool { return r.ID == id })
	if i < 0 {
		return nil
	}
	return e.done[i]
}

// WhatIf plays the traffic around a request again and again, each time without one of the others or with another setting, and returns what
// would have helped. That takes some milliseconds, so it isn't done for each request, only when somebody asks.
func (e *Engine) WhatIf(id string) []What {
	e.mu.Lock()
	rec, settings, costs := e.recording(), e.planner.Settings, *e.planner.Costs
	e.mu.Unlock()
	return whatIf(rec, settings, costs, e.longest, id)
}

func whatIf(rec Recording, settings Settings, costs Costs, longest int, id string) []What {
	me := slices.IndexFunc(rec.Arrivals, func(a Arrival) bool { return a.ID == id })
	if me < 0 {
		return nil
	}
	play := func(s Settings, r Recording) (Outcome, bool) {
		out := Simulate(s, costs, longest, r, true)
		i := slices.IndexFunc(out, func(o Outcome) bool { return o.ID == id })
		if i < 0 {
			return Outcome{}, false
		}
		return out[i], true
	}
	now, ok := play(settings, rec)
	if !ok {
		return nil
	}
	// Whoever came after this request was done can't have changed anything.
	late := rec.Arrivals[me].At + now.Total*1.5
	rec.Arrivals = slices.DeleteFunc(slices.Clone(rec.Arrivals), func(a Arrival) bool { return a.At > late })
	me = slices.IndexFunc(rec.Arrivals, func(a Arrival) bool { return a.ID == id })
	// On a busy server there can be thousands. Only those with the most work can have made a real difference.
	suspects := map[string]bool{}
	byWork := slices.Clone(rec.Arrivals)
	slices.SortFunc(byWork, func(a, b Arrival) int { return cmp.Compare(b.Length+3*b.Wrote, a.Length+3*a.Wrote) })
	for _, a := range byWork[:min(len(byWork), 40)] {
		suspects[a.ID] = true
	}
	var list []What
	try := func(w What, s Settings, r Recording) {
		if then, ok := play(s, r); ok {
			w.First, w.Total = now.First-then.First, now.Total-then.Total
			if w.Total > 0.05*now.Total || w.First > 0.05*now.First && w.First > 0.02 {
				list = append(list, w)
			}
		}
	}
	for i, a := range rec.Arrivals {
		if a.ID != id && suspects[a.ID] {
			try(What{If: "without", ID: a.ID, User: a.User, Prompt: a.Length, Wrote: a.Wrote}, settings,
				Recording{rec.Remembered, slices.Delete(slices.Clone(rec.Arrivals), i, i+1)})
		}
	}
	slices.SortStableFunc(list, func(a, b What) int { return cmp.Compare(b.Total+b.First, a.Total+a.First) })
	list = list[:min(len(list), 3)]
	other := settings
	other.Fair = !other.Fair
	if other.Fair {
		try(What{If: "fair turns"}, other, rec)
	} else {
		try(What{If: "first come, first served"}, other, rec)
	}
	other = settings
	other.Memory *= 2
	try(What{If: "twice the memory"}, other, rec)
	other = settings
	other.Batch = max(1, other.Batch/4)
	try(What{If: "smaller steps"}, other, rec)
	try(What{If: "alone"}, settings, Recording{rec.Remembered, rec.Arrivals[me : me+1]})
	return list
}

func size(prompt, wrote int) string {
	if prompt > 4*wrote {
		return fmt.Sprintf("%s-token text", number(prompt))
	}
	return fmt.Sprintf("%s-token answer", number(wrote))
}

func number(n int) string {
	if n >= 1000 {
		return fmt.Sprintf("%d,%03d", n/1000, n%1000)
	}
	return fmt.Sprint(n)
}

// Text prints a receipt. Without names, it doesn't say who the others were.
func (c *Receipt) Text(what []What, names bool) string {
	var b strings.Builder
	line := func(format string, a ...any) { fmt.Fprintf(&b, format+"\n", a...) }
	row := func(name string, t float64, note string) {
		if t >= 0.0005 {
			line("%s", strings.TrimRight(fmt.Sprintf("  %-36s%8.2f s   %s", name, t, note), " "))
		}
	}
	line("  RECEIPT %s%s", c.ID, strings.Repeat(" ", max(1, 20-len(c.ID)))+c.Arrived.Format("2 Jan 2006, 15:04:05"))
	line("")
	note := number(c.Prompt) + " tokens"
	if c.Remembered > 0 {
		note += fmt.Sprintf(", %s of them remembered", number(c.Remembered))
	}
	row("Reading your text", c.Whole.Reading, note)
	row("Writing the answer", c.Whole.Writing, number(c.Wrote)+" tokens")
	row("Waiting for others", c.Whole.Waited(), "")
	why := map[string]float64{}
	for _, s := range c.Whole.Others {
		for w, t := range s.Why {
			why[w] += t
		}
	}
	row("  for a place in memory", why[Memory], "")
	row("  behind someone who didn't fit", why[Line], "")
	row("  while others had their turn", why[Turn], "")
	row("  sharing each step with others", why[Shared], "")
	row("The server itself", c.Whole.Server, "")
	line("  %s", strings.Repeat("-", 47))
	row("Total", c.Total, fmt.Sprintf("the first word came after %.2f s", c.First))
	if len(what) > 0 {
		line("\n  What would have changed that")
		for _, w := range what {
			name := w.If
			switch w.If {
			case "without":
				who := "someone else's"
				if names {
					who = w.User + "'s"
				}
				name = fmt.Sprintf("without %s %s", who, size(w.Prompt, w.Wrote))
			case "alone":
				name = "nobody else on the server"
			}
			note := ""
			if w.Total < 0.05*c.Total || w.First > 0.3*c.First {
				note = fmt.Sprintf("the first word %.2f s sooner", w.First)
			}
			t := fmt.Sprintf("%6.2f s faster", w.Total)
			if w.Total < 0 {
				t = fmt.Sprintf("%6.2f s slower", -w.Total)
			}
			line("%s", strings.TrimRight(fmt.Sprintf("  %-36s  %s   %s", name, t, note), " "))
		}
	}
	return b.String()
}
