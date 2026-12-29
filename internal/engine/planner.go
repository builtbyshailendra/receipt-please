// Package engine decides which tokens the model works on next, and keeps the books: where the time went, and who had to wait for whom.
//
// The decisions are made by a Planner that knows neither the model nor the clock. The real server runs it with both. A simulation runs the
// same Planner with a formula for the time, which is how a receipt can say what other settings would have changed.
package engine

import (
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"math"
	"slices"

	"github.com/builtbyshailendra/receipt-please/internal/model"
)

// PageLength is the number of tokens in a page of memory.
const PageLength = model.PageLength

// Settings are what an operator can choose.
type Settings struct {
	Memory int    `json:"memory"` // tokens that fit into memory, for all requests together
	Batch  int    `json:"batch"`  // tokens that are worked on together in one step, at most
	Fair   bool   `json:"fair"`   // the user who got the least so far goes first. Otherwise it's first come, first served
	Reuse  string `json:"reuse"`  // who may use again what was read before: "own" (only the same user), "all" or "off"
}

// Job is one request on its way through the server.
type Job struct {
	ID, User string
	Prompt   []int    // its tokens. A simulation doesn't have them
	Length   int      // how many those are
	Most     int      // how many tokens it may write
	Names    []uint64 // one for each full page of its text. The same name means the same text up to that point

	Read, Wrote, Reused int
	pages               []*page
	book                book
	number              int // its place in the order of arrival
	run                 *running
}

// page is a piece of memory for 32 tokens. Several jobs can share one if their prompts begin the same way.
type page struct {
	*model.Page
	users int
	name  uint64 // 0 if nobody else could use it
	last  int    // the step in which it was used
}

// Part is what one job gets in one step.
type Part struct {
	*Job
	Tokens int  // from its prompt, or the one that it wrote last
	From   int  // the position of the first
	Asks   bool // it wants to know the next word after this
}

// Planner holds the state of the server between two steps.
type Planner struct {
	Settings
	Costs   *Costs
	Waiting []*Job
	Running []*Job
	pages   []*page
	known   map[uint64]*page
	served  map[string]float64 // seconds of work for each user
	step    int
	count   int
	longest int
	quick   bool // don't keep books. A simulation that only asks "how long?" is much faster that way
	watch   func(Step)
}

// NewPlanner makes a planner. newPage makes one page of real memory, or nil for a simulation.
func NewPlanner(s Settings, c *Costs, longest int, newPage func() *model.Page) *Planner {
	s.Batch = max(1, s.Batch)
	p := &Planner{Settings: s, Costs: c, known: map[uint64]*page{}, served: map[string]float64{}, longest: longest}
	for range max(2, s.Memory/PageLength) {
		g := &page{}
		if newPage != nil {
			g.Page = newPage()
		}
		p.pages = append(p.pages, g)
	}
	return p
}

func pagesFor(tokens int) int { return (tokens + PageLength - 1) / PageLength }

// Fits says if a job could ever run here.
func (p *Planner) Fits(j *Job) bool {
	return j.Length > 0 && j.Length+j.Most <= p.longest && pagesFor(j.Length+j.Most) <= len(p.pages)
}

// Add puts a new job into the queue.
func (p *Planner) Add(j *Job, now float64) {
	p.count++
	j.number = p.count
	j.book.begin(now)
	// Somebody who was away doesn't get to save up time. Everybody who comes back starts level with the one who got the least.
	least, active := math.Inf(1), false
	for _, o := range slices.Concat(p.Running, p.Waiting) {
		least = min(least, p.served[o.User])
		active = active || o.User == j.User
	}
	if !active && !math.IsInf(least, 1) {
		p.served[j.User] = max(p.served[j.User], least)
	}
	p.Waiting = append(p.Waiting, j)
}

// before says who goes first.
func (p *Planner) before(a, b *Job) int {
	if p.Fair {
		if c := cmp.Compare(p.served[a.User], p.served[b.User]); c != 0 {
			return c
		}
	}
	return cmp.Compare(a.number, b.number)
}

// found counts the pages at the start of a prompt that are still in memory. The last token always has to be read again, because only
// reading it tells what comes next.
func (p *Planner) found(j *Job) []*page {
	var list []*page
	if p.Reuse != "off" {
		for i, name := range j.Names {
			g := p.known[name]
			if g == nil || (i+1)*PageLength >= j.Length {
				break
			}
			list = append(list, g)
		}
	}
	return list
}

// room says if a job fits into memory now, and with which pages from before.
func (p *Planner) room(j *Job) ([]*page, bool) {
	old := p.found(j)
	free := 0
	for _, g := range p.pages {
		if g.users == 0 {
			free++
		}
	}
	for _, g := range old {
		if g.users == 0 {
			free--
		}
	}
	return old, pagesFor(j.Length+j.Most)-len(old) <= free
}

// admit gives a job its memory, for the whole prompt and everything it may write. So a job that has started never has to stop.
func (p *Planner) admit(j *Job, old []*page) {
	for _, g := range old {
		g.users++
	}
	j.pages = append(j.pages, old...)
	j.Reused = len(old) * PageLength
	j.Read = j.Reused
	for range pagesFor(j.Length+j.Most) - len(old) {
		// Take an empty page if there is one, and otherwise the one that nobody has asked for in the longest time.
		var best *page
		for _, g := range p.pages {
			if g.users == 0 && (best == nil || cmp.Or(cmp.Compare(min(g.name, 1), min(best.name, 1)), cmp.Compare(g.last, best.last)) < 0) {
				best = g
			}
		}
		if best.name != 0 {
			delete(p.known, best.name)
			best.name = 0
		}
		best.users++
		j.pages = append(j.pages, best)
	}
	p.Running = append(p.Running, j)
}

// Plan chooses the tokens for the next step. Nil means that there is nothing to do.
func (p *Planner) Plan() []Part {
	p.step++
	slices.SortStableFunc(p.Waiting, p.before)
	for len(p.Waiting) > 0 && len(p.Running) < p.Batch {
		old, ok := p.room(p.Waiting[0])
		if !ok {
			break
		}
		p.admit(p.Waiting[0], old)
		p.Waiting = p.Waiting[1:]
	}
	var parts []Part
	left := p.Batch
	var reading []*Job
	for _, j := range p.Running { // whoever writes goes first, so that no answer stops in the middle
		if j.Read < j.Length {
			reading = append(reading, j)
		} else if left > 0 {
			parts = append(parts, Part{j, 1, j.Length + j.Wrote - 1, true})
			left--
		}
	}
	slices.SortStableFunc(reading, p.before)
	for _, j := range reading {
		if n := min(left, j.Length-j.Read); n > 0 {
			parts = append(parts, Part{j, n, j.Read, j.Read+n == j.Length})
			left -= n
		}
	}
	return parts
}

// Done writes down what happened in a step that took from start to end. Every part that asked for the next word has got it.
func (p *Planner) Done(parts []Part, start, end float64) {
	if !p.quick {
		p.keepBooks(parts, start, end)
	}
	for _, x := range parts {
		j := x.Job
		p.served[j.User] += p.Costs.Of(x)
		if j.Read < j.Length {
			j.Read += x.Tokens
			for i := x.From / PageLength; i < len(j.Names) && (i+1)*PageLength <= j.Read; i++ {
				if g := j.pages[i]; p.Reuse != "off" && g.name == 0 && p.known[j.Names[i]] == nil {
					g.name = j.Names[i]
					p.known[g.name] = g
				}
			}
		}
		if x.Asks {
			if j.Wrote++; j.Wrote == 1 {
				j.book.first = end
			}
		}
		for _, g := range j.pages {
			g.last = p.step
		}
	}
}

// Leave takes a job out, because it's done or because its user has gone.
func (p *Planner) Leave(j *Job, now float64) {
	j.book.finish(now)
	if j.Wrote > 0 && p.Reuse != "off" { // the next message of this conversation will begin with this answer
		for i := j.Length / PageLength; i < len(j.Names) && (i+1)*PageLength < j.Length+j.Wrote; i++ {
			if g := j.pages[i]; g.name == 0 && p.known[j.Names[i]] == nil {
				g.name = j.Names[i]
				p.known[g.name] = g
			}
		}
	}
	same := func(o *Job) bool { return o == j }
	p.Waiting = slices.DeleteFunc(p.Waiting, same)
	p.Running = slices.DeleteFunc(p.Running, same)
	for _, g := range j.pages {
		g.users--
	}
	j.pages = nil
}

// Remembered lists the pages that nobody uses right now but that somebody could use again, the oldest first.
func (p *Planner) Remembered() []uint64 {
	var list []*page
	for _, g := range p.pages {
		if g.name != 0 && g.users == 0 {
			list = append(list, g)
		}
	}
	slices.SortFunc(list, func(a, b *page) int { return cmp.Compare(a.last, b.last) })
	names := make([]uint64, len(list))
	for i, g := range list {
		names[i] = g.name
	}
	return names
}

// Names gives a name to each full page of a text. It depends on everything before it, and on the owner. The names can't be guessed or
// forged, because a wrong match would let somebody continue a stranger's text.
func Names(owner string, tokens []int) []uint64 {
	var names []uint64
	h := sha256.Sum256([]byte(owner))
	for ; len(tokens) >= PageLength; tokens = tokens[PageLength:] {
		b := h[:]
		for _, t := range tokens[:PageLength] {
			b = binary.LittleEndian.AppendUint32(b, uint32(t))
		}
		h = sha256.Sum256(b)
		names = append(names, max(1, binary.LittleEndian.Uint64(h[:])))
	}
	return names
}
