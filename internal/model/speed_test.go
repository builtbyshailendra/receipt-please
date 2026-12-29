package model

import (
	"fmt"
	"os"
	"testing"

	"github.com/builtbyshailendra/receipt-please/internal/gguf"
)

func BenchmarkStep(b *testing.B) {
	path := os.Getenv("MODEL")
	if path == "" {
		b.Skip("set MODEL to a model file")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		b.Fatal(err)
	}
	f, err := gguf.Read(data)
	if err != nil {
		b.Fatal(err)
	}
	for _, cpus := range []int{1, 2} {
		m, err := New(f, cpus)
		if err != nil {
			b.Fatal(err)
		}
		var pages []*Page
		for range 40 {
			pages = append(pages, m.NewPage())
		}
		for _, n := range []int{1, 4, 16, 64} {
			for _, at := range []int{0, 1000} {
				if n > 1 && at > 0 && n < 64 {
					continue
				}
				b.Run(fmt.Sprintf("cpus=%d/tokens=%d/after=%d", cpus, n, at), func(b *testing.B) {
					var rows []Row
					for i := range n {
						rows = append(rows, Row{Token: 100 + i, At: at + i, Pages: pages, Want: i == n-1})
					}
					for b.Loop() {
						m.Step(rows)
					}
					b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
				})
			}
		}
	}
}

func BenchmarkInnerLoops(b *testing.B) {
	x, y := random(1024, 5), make([]float32, 1024)
	b.Run("softmax-1024", func(b *testing.B) {
		for b.Loop() {
			copy(y, x)
			softmax(y)
		}
	})
	q, keys, out := random(64, 1), random(64*PageLength, 1), random(64, 1)
	how := (*[PageLength]float32)(random(PageLength, 1))
	b.Run("scores", func(b *testing.B) {
		for b.Loop() {
			scores(q, keys, how, 1)
		}
	})
	b.Run("blend", func(b *testing.B) {
		for b.Loop() {
			blend(out, keys, how)
		}
	})
	b.Run("swiglu-1536", func(b *testing.B) {
		x, y := random(1536, 5), random(1536, 1)
		for b.Loop() {
			swiGLU(x, y)
		}
	})
	var s quantized
	s.fit(1, 576)
	b.Run("quantize-576", func(b *testing.B) {
		for b.Loop() {
			s.quantize(0, x[:576])
		}
	})
	strip, to := random(18*48, 1), [8]float32{}
	b.Run("mul4-8x576", func(b *testing.B) {
		for b.Loop() {
			mul4(strip, s.bytes, s.scale, s.sum, &to)
		}
	})
}
