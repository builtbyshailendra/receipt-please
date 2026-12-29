package engine

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"time"

	"github.com/builtbyshailendra/receipt-please/internal/model"
)

// Runner is what does the work. It's the language model, or a stand-in for tests.
type Runner interface {
	Step([]model.Row) [][]float32
	NewPage() *model.Page
}

// Request is what a user asks for.
type Request struct {
	ID, User    string
	Owner       string // whose earlier texts may be used again. Nobody else can find out whether they are still in memory
	Prompt      []int
	Most        int           // tokens to write
	Temperature float64       // 0 always takes the likeliest word
	TopP        float64       // look only at the likeliest words that make up this share together
	Seed        uint64        // the same seed gives the same answer
	Fixed       bool          // write exactly as many tokens as asked for, even if the model thinks it's done
	Patience    time.Duration // refuse at once if the first word would take longer than this. 0 means never
	Say         func(token int) bool
	// Say gets each token as soon as it's there. If it returns false, the answer ends. It mustn't take long.
}

// ErrBusy says that the server refused a request, because the user would have had to wait too long.
type ErrBusy struct {
	Wait  time.Duration // how long the first word would have taken
	Retry time.Duration // when to try again
}

func (e *ErrBusy) Error() string {
	return fmt.Sprintf("the server is busy: the first word would take about %.1f s", e.Wait.Seconds())
}

// ErrTooLong says that a request can never be answered here.
var ErrTooLong = errors.New("the text is too long for this server")

// Engine runs a planner with a real model and a real clock.
type Engine struct {
	runner  Runner
	longest int
	end     int // the token that ends an answer
	start   time.Time
	wake    chan struct{}

	// Breath is called after each step, for places where others can't run in the meantime, like a browser.
	Breath func()
	// Watch gets a report of each step, and Ended each receipt. They mustn't take long.
	Watch func(Step)
	Ended func(*Receipt)

	mu      sync.Mutex
	planner *Planner
	live    map[*Job]bool
	record  Recording // since the last time that there was nothing to do
	done    []*Receipt
	Totals  Totals
}

// Step is a report of one step.
type Step struct {
	Start   float64    `json:"start"`
	End     float64    `json:"end"`
	Parts   []StepPart `json:"parts"`
	Waiting []StepPart `json:"waiting,omitempty"` // they got nothing
}

// StepPart is what one request got in a step.
type StepPart struct {
	ID     string  `json:"id"`
	User   string  `json:"user"`
	Tokens int     `json:"tokens"`
	Reads  bool    `json:"reads,omitempty"`
	Share  float64 `json:"share"` // of the step's time. What's missing to 1 is what a step costs by itself
}

// report describes a step for those who watch.
func (p *Planner) report(parts []Part, start, end float64) Step {
	s := Step{Start: start, End: end}
	total := p.Costs.Step(parts)
	for _, x := range parts {
		s.Parts = append(s.Parts, StepPart{x.ID, x.User, x.Tokens, x.From < x.Length, p.Costs.Of(x) / total})
	}
	for _, j := range p.Waiting {
		s.Waiting = append(s.Waiting, StepPart{ID: j.ID, User: j.User})
	}
	return s
}

type running struct {
	Request
	last  int
	text  []int
	rand  *rand.Rand
	ctx   context.Context
	ended chan *Receipt
}

// Totals counts everything since the start.
type Totals struct {
	Steps                     int
	Read, Remembered, Written int
	Answered, Left, Refused   int
	Busy                      float64            // seconds
	Delay                     map[string]float64 // seconds that the requests of each user cost others
}

// New makes an engine. Its Run has to be called to start it.
func New(r Runner, longest, end int, s Settings) *Engine {
	return &Engine{runner: r, longest: longest, end: end, start: time.Now(), wake: make(chan struct{}, 1), live: map[*Job]bool{},
		planner: NewPlanner(s, &Costs{}, longest, r.NewPage), Totals: Totals{Delay: map[string]float64{}}}
}

func (e *Engine) now() float64 { return time.Since(e.start).Seconds() }

// Time turns the engine's clock into the usual one.
func (e *Engine) Time(at float64) time.Time {
	return e.start.Add(time.Duration(at * float64(time.Second)))
}

// Warm runs a few steps of different sizes, so that the engine knows how long they take before the first request comes.
func (e *Engine) Warm() {
	var pages []*model.Page
	for _, g := range e.planner.pages {
		pages = append(pages, g.Page)
	}
	room := min(len(pages)*PageLength, e.longest)
	for _, n := range []int{1, 4, 16, 64} {
		for _, from := range []int{0, 1000} {
			for _, ask := range []bool{false, true} {
				if n > e.planner.Batch || from+n > room {
					continue
				}
				rows := make([]model.Row, n)
				for i := range rows {
					rows[i] = model.Row{Token: 100 + i, At: from + i, Pages: pages, Want: ask && i == n-1}
				}
				for range 2 { // the first time, everything is a little slower
					t := time.Now()
					e.runner.Step(rows)
					e.planner.Costs.Learn([]Part{{Job: &Job{}, Tokens: n, From: from, Asks: ask}}, time.Since(t).Seconds())
				}
			}
		}
	}
}

// Do answers a request. It returns when the answer is complete, or when ctx ends.
func (e *Engine) Do(ctx context.Context, r Request) (*Receipt, error) {
	j := &Job{ID: r.ID, User: r.User, Prompt: r.Prompt, Length: len(r.Prompt), Most: r.Most}
	run := &running{Request: r, ctx: ctx, ended: make(chan *Receipt, 1), rand: rand.New(rand.NewPCG(r.Seed, 0))}
	j.run = run
	e.mu.Lock()
	j.Names = Names(e.owner(r), r.Prompt)
	if r.Most < 1 || !e.planner.Fits(j) {
		e.mu.Unlock()
		return nil, ErrTooLong
	}
	now := e.now()
	if len(e.live) == 0 {
		e.record = Recording{Remembered: e.planner.Remembered()}
	}
	if r.Patience > 0 {
		if wait, retry := e.forecast(j, now, r.Patience.Seconds()); wait > r.Patience.Seconds() {
			e.Totals.Refused++
			e.mu.Unlock()
			return nil, &ErrBusy{seconds(wait), seconds(retry)}
		}
	}
	e.live[j] = true
	e.planner.Add(j, now)
	e.record.Arrivals = append(e.record.Arrivals, Arrival{ID: j.ID, User: j.User, At: now, Length: j.Length, Most: j.Most, Names: j.Names})
	e.mu.Unlock()
	select {
	case e.wake <- struct{}{}:
	default:
	}
	receipt := <-run.ended
	if receipt.Ended == "left" {
		return receipt, ctx.Err()
	}
	return receipt, nil
}

func (e *Engine) owner(r Request) string {
	if e.planner.Reuse == "own" {
		return r.Owner
	}
	return ""
}

func seconds(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }

// Run does the work until ctx ends.
func (e *Engine) Run(ctx context.Context) {
	last := 0.0 // when the step before this one ended
	for {
		e.mu.Lock()
		for j := range e.live {
			if j.run.ctx.Err() != nil {
				e.leave(j, "left")
			}
		}
		parts := e.planner.Plan()
		rows := e.rows(parts)
		e.mu.Unlock()
		if len(parts) == 0 {
			last = 0
			select {
			case <-ctx.Done():
				return
			case <-e.wake:
				continue
			}
		}
		start := e.now()
		scores := e.runner.Step(rows)
		next := map[*Job]int{}
		for _, x := range parts {
			if x.Asks {
				next[x.Job] = x.run.pick(scores[len(next)])
			}
		}
		end := e.now()

		e.mu.Lock()
		if last == 0 {
			last = start
		}
		e.planner.Costs.Learn(parts, end-last)
		last = end
		if e.Watch != nil {
			e.Watch(e.planner.report(parts, start, end))
		}
		e.planner.Done(parts, start, end)
		e.Totals.Steps++
		e.Totals.Busy += end - start
		for _, x := range parts {
			if x.From < x.Length {
				e.Totals.Read += x.Tokens
			}
			token, ok := next[x.Job]
			if !ok {
				continue
			}
			r := x.run
			r.last = token
			e.Totals.Written++
			switch {
			case token == e.end && !r.Fixed:
				e.leave(x.Job, "stop")
			case !r.Say(token):
				r.text = append(r.text, token)
				e.leave(x.Job, "stop")
			default:
				if r.text = append(r.text, token); len(r.text) == r.Most {
					e.leave(x.Job, "length")
				}
			}
		}
		e.mu.Unlock()
		if e.Breath != nil {
			e.Breath()
		}
	}
}

func (e *Engine) rows(parts []Part) []model.Row {
	var rows []model.Row
	for _, x := range parts {
		pages := make([]*model.Page, len(x.pages))
		for i, g := range x.pages {
			pages[i] = g.Page
		}
		for i := range x.Tokens {
			token := 0
			if at := x.From + i; at < x.Length {
				token = x.Prompt[at]
			} else {
				token = x.run.last
			}
			rows = append(rows, model.Row{Token: token, At: x.From + i, Pages: pages, Want: x.Asks && i == x.Tokens-1})
		}
	}
	return rows
}

// leave ends a job and writes its receipt. It's called with mu held.
func (e *Engine) leave(j *Job, why string) {
	r := j.run
	j.Names = Names(e.owner(r.Request), append(slices.Clone(j.Prompt), r.text...))
	e.planner.Leave(j, e.now())
	delete(e.live, j)
	for i := range e.record.Arrivals {
		if a := &e.record.Arrivals[i]; a.ID == j.ID {
			a.Wrote, a.Names = j.Wrote, j.Names
			if why == "left" {
				a.Wrote = max(1, a.Wrote)
			}
		}
	}
	if len(e.record.Arrivals) > 2000 { // a server that's never idle can't keep everything
		e.record.Arrivals = slices.Clone(e.record.Arrivals[1000:])
	}
	receipt := e.receipt(j, why)
	for _, s := range receipt.Whole.Others {
		e.Totals.Delay[s.User] += s.Seconds
	}
	e.Totals.Remembered += j.Reused
	if why == "left" {
		e.Totals.Left++
	} else {
		e.Totals.Answered++
	}
	if e.done = append(e.done, receipt); len(e.done) > 1000 {
		e.done = slices.Clone(e.done[500:])
	}
	if e.Ended != nil {
		e.Ended(receipt)
	}
	r.ended <- receipt
}

// pick chooses the next token by its score.
func (r *running) pick(scores []float32) int {
	best := 0
	for i, s := range scores {
		if s > scores[best] {
			best = i
		}
	}
	if r.Temperature <= 0 {
		return best
	}
	type chance struct {
		token int
		p     float64
	}
	var list []chance
	for i, s := range scores {
		if d := float64(s-scores[best]) / r.Temperature; d > -14 { // anything below has less than a millionth of the best one's chance
			list = append(list, chance{i, math.Exp(d)})
		}
	}
	slices.SortFunc(list, func(a, b chance) int {
		if a.p != b.p {
			if a.p > b.p {
				return -1
			}
			return 1
		}
		return a.token - b.token
	})
	total := 0.0
	for _, c := range list {
		total += c.p
	}
	if r.TopP > 0 && r.TopP < 1 {
		sum := 0.0
		for i, c := range list {
			if sum += c.p; sum >= r.TopP*total {
				list, total = list[:i+1], sum
				break
			}
		}
	}
	at := r.rand.Float64() * total
	for _, c := range list {
		if at -= c.p; at <= 0 {
			return c.token
		}
	}
	return best
}

// State is a look at the server right now.
type State struct {
	Settings         Settings `json:"settings"`
	Costs            Costs    `json:"costs"`
	Waiting, Running int
	Used, Remembered int // tokens of memory
	Totals           Totals
}

// Look returns the state.
func (e *Engine) Look() State {
	e.mu.Lock()
	defer e.mu.Unlock()
	s := State{Settings: e.planner.Settings, Costs: *e.planner.Costs, Waiting: len(e.planner.Waiting), Running: len(e.planner.Running), Totals: e.Totals}
	s.Totals.Delay = map[string]float64{}
	for u, t := range e.Totals.Delay {
		s.Totals.Delay[u] = t
	}
	for _, g := range e.planner.pages {
		if g.users > 0 {
			s.Used += PageLength
		} else if g.name != 0 {
			s.Remembered += PageLength
		}
	}
	return s
}

// Change sets new settings for the next requests. The size of the memory can't be changed while the server runs.
func (e *Engine) Change(s Settings) {
	e.mu.Lock()
	defer e.mu.Unlock()
	s.Memory, s.Batch = e.planner.Memory, max(1, s.Batch)
	e.planner.Settings = s
}

// Record returns what happened since the server was last idle.
func (e *Engine) Record() Recording {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.recording()
}

// recording is a copy that a simulation can use. Whoever isn't done yet is taken to write as much as he may.
func (e *Engine) recording() Recording {
	r := Recording{Remembered: slices.Clone(e.record.Remembered)}
	for _, a := range e.record.Arrivals {
		if a.Wrote == 0 {
			a.Wrote = a.Most
		}
		r.Arrivals = append(r.Arrivals, a)
	}
	return r
}

// forecast says how long a job would wait for its first word if it came now, and after what time it would wait less than the limit.
func (e *Engine) forecast(j *Job, now, limit float64) (wait, retry float64) {
	if wait = e.planner.Forecast(j, now, now); wait <= limit {
		return wait, 0
	}
	low, high := 0.0, 1.0
	for e.planner.Forecast(j, now, now+high) > limit && high < 600 {
		low, high = high, 2*high
	}
	for range 5 {
		if mid := (low + high) / 2; e.planner.Forecast(j, now, now+mid) > limit {
			low = mid
		} else {
			high = mid
		}
	}
	return wait, high*1.05 + 0.1 // the future is never exactly as planned
}
