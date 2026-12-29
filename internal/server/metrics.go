package server

import (
	"cmp"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"

	"github.com/builtbyshailendra/receipt-please/internal/engine"
)

var buckets = []float64{0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120}

type histogram struct {
	counts [13]int
	sum    float64
	total  int
}

func (h *histogram) add(v float64) {
	i, _ := slices.BinarySearch(buckets, v)
	h.counts[i]++
	h.sum += v
	h.total++
}

func (h *histogram) print(w io.Writer, name, help string) {
	fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name)
	n := 0
	for i, b := range buckets {
		n += h.counts[i]
		fmt.Fprintf(w, "%s_bucket{le=\"%v\"} %d\n", name, b, n)
	}
	fmt.Fprintf(w, "%s_bucket{le=\"+Inf\"} %d\n%s_sum %v\n%s_count %d\n", name, h.total, name, h.sum, name, h.total)
}

type metrics struct {
	refused atomic.Int64
	mu      sync.Mutex
	first   histogram
	whole   histogram
	parts   map[string]float64
}

func (m *metrics) add(r *engine.Receipt) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.first.add(r.First)
	m.whole.add(r.Total)
	if m.parts == nil {
		m.parts = map[string]float64{}
	}
	m.parts["reading"] += r.Whole.Reading
	m.parts["writing"] += r.Whole.Writing
	m.parts["server"] += r.Whole.Server
	for _, o := range r.Whole.Others {
		for why, t := range o.Why {
			m.parts["waiting_"+why] += t
		}
	}
}

func (s *Server) showMetrics(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	state := s.Engine.Look()
	t := state.Totals
	one := func(name, kind, help string) { fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, kind) }
	one("receipt_requests_total", "counter", "Requests, by how they ended.")
	fmt.Fprintf(w, "receipt_requests_total{end=\"answered\"} %d\nreceipt_requests_total{end=\"left\"} %d\nreceipt_requests_total{end=\"refused\"} %d\n", t.Answered, t.Left, t.Refused)
	one("receipt_tokens_total", "counter", "Tokens that were read, written, or didn't have to be read again.")
	fmt.Fprintf(w, "receipt_tokens_total{kind=\"read\"} %d\nreceipt_tokens_total{kind=\"written\"} %d\nreceipt_tokens_total{kind=\"remembered\"} %d\n", t.Read, t.Written, t.Remembered)
	one("receipt_requests", "gauge", "Requests that are here right now.")
	fmt.Fprintf(w, "receipt_requests{state=\"waiting\"} %d\nreceipt_requests{state=\"running\"} %d\n", state.Waiting, state.Running)
	one("receipt_memory_tokens", "gauge", "Tokens in memory.")
	fmt.Fprintf(w, "receipt_memory_tokens{state=\"used\"} %d\nreceipt_memory_tokens{state=\"remembered\"} %d\nreceipt_memory_tokens{state=\"free\"} %d\n",
		state.Used, state.Remembered, state.Settings.Memory/engine.PageLength*engine.PageLength-state.Used-state.Remembered)
	one("receipt_busy_seconds_total", "counter", "Time in which the model worked.")
	fmt.Fprintf(w, "receipt_busy_seconds_total %v\n", t.Busy)
	s.metrics.mu.Lock()
	defer s.metrics.mu.Unlock()
	one("receipt_seconds_total", "counter", "Where the time of all requests went.")
	for _, k := range slices.Sorted(maps.Keys(s.metrics.parts)) {
		fmt.Fprintf(w, "receipt_seconds_total{part=%q} %v\n", k, s.metrics.parts[k])
	}
	one("receipt_delay_seconds_total", "counter", "How long others waited while this user's requests were worked on. The 20 worst.")
	users := slices.SortedFunc(maps.Keys(t.Delay), func(a, b string) int { return cmp.Or(cmp.Compare(t.Delay[b], t.Delay[a]), cmp.Compare(a, b)) })
	for _, u := range users[:min(20, len(users))] {
		fmt.Fprintf(w, "receipt_delay_seconds_total{user=%s} %v\n", strconv.Quote(u), t.Delay[u])
	}
	s.metrics.first.print(w, "receipt_first_word_seconds", "Time until the first word.")
	s.metrics.whole.print(w, "receipt_answer_seconds", "Time until the last word.")
}

// watchers are pages that show the server's work live.
type watchers struct {
	mu   sync.Mutex
	list map[chan any]bool
}

func (x *watchers) tell(s any) {
	x.mu.Lock()
	defer x.mu.Unlock()
	for c := range x.list {
		select {
		case c <- s:
		default: // too slow. It misses this step
		}
	}
}

func (s *Server) steps(w http.ResponseWriter, r *http.Request) {
	c := make(chan any, 256)
	s.watch.mu.Lock()
	if s.watch.list == nil {
		s.watch.list = map[chan any]bool{}
	}
	s.watch.list[c] = true
	s.watch.mu.Unlock()
	defer func() {
		s.watch.mu.Lock()
		delete(s.watch.list, c)
		s.watch.mu.Unlock()
	}()
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-store")
	stream := http.NewResponseController(w)
	stream.Flush()
	for {
		select {
		case <-r.Context().Done():
			return
		case x := <-c:
			kind := "step"
			if r, ok := x.(*engine.Receipt); ok {
				kind = "receipt"
				slip := *r
				slip.What = s.Engine.WhatIf(r.ID)
				x = slip
			}
			b, _ := json.Marshal(x)
			if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", kind, b); err != nil || stream.Flush() != nil {
				return
			}
		}
	}
}
