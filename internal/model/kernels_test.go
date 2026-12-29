package model

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/builtbyshailendra/receipt-please/internal/gguf"
)

func random(n int, size float32) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = (rand.Float32()*2 - 1) * size
	}
	return x
}

func near(t *testing.T, what string, got, want []float32, allowed float64) {
	t.Helper()
	for i := range want {
		if d := math.Abs(float64(got[i] - want[i])); d > allowed*(1+math.Abs(float64(want[i]))) || math.IsNaN(float64(got[i])) {
			t.Fatalf("%s: number %d is %v, but the plain version says %v", what, i, got[i], want[i])
		}
	}
}

// weights makes a table in the form that model files have, together with the numbers that it stands for.
func weights(kind gguf.Kind, cols, rows int) (*gguf.Tensor, []float32) {
	size := map[gguf.Kind]int{gguf.Q41: 20, gguf.Q80: 34}[kind]
	t := &gguf.Tensor{Name: "test", Dims: []int{cols, rows}, Kind: kind, Data: make([]byte, cols*rows/32*size)}
	truth := make([]float32, cols*rows)
	for b := range cols * rows / 32 {
		in := t.Data[b*size:][:size]
		for i := range in {
			in[i] = byte(rand.Uint32())
		}
		in[0], in[1] = byte(rand.Uint32()), 0x30|byte(rand.IntN(4)) // a sensible factor
		d := gguf.Half(in)
		for c := range 32 {
			if kind == gguf.Q80 {
				truth[b*32+c] = d * float32(int8(in[2+c]))
				continue
			}
			in[2], in[3] = byte(b), 0xb8
			truth[b*32+c] = d*float32(in[4+c%16]>>(c/16*4)&15) + gguf.Half(in[2:])
		}
	}
	return t, truth
}

func TestTables(t *testing.T) {
	for _, kind := range []gguf.Kind{gguf.Q41, gguf.Q80} {
		cols, rows, n := 96, 24, 3
		file, truth := weights(kind, cols, rows)
		m, err := pack(file)
		if err != nil {
			t.Fatal(err)
		}
		x := random(n*cols, 3)
		var s quantized
		s.fit(n, cols)
		for i := range n {
			s.quantize(i, x[i*cols:][:cols])
		}
		want := make([]float32, n*rows)
		for i := range n {
			for r := range rows {
				t := float64(0)
				for c := range cols {
					t += float64(truth[r*cols+c]) * float64(float32(s.bytes[i*cols+c])*s.scale[(i*cols+c)/32])
				}
				want[i*rows+r] = float32(t)
			}
		}
		got := make([]float32, n*rows)
		for me := range 2 { // two threads, one after the other
			m.mul(&s, n, got, me, 2)
		}
		near(t, "the fast version", got, want, 1e-5)
		for i := range n {
			for r := 0; r < rows; r += 8 {
				var out [8]float32
				strip := m.data[r/8*m.strip:][:m.strip]
				blocks := m.blocks
				if kind == gguf.Q80 {
					plainMul8(strip, s.bytes[i*cols:][:cols], s.scale[i*blocks:][:blocks], s.count[i*blocks:][:blocks], &out)
				} else {
					plainMul4(strip, s.bytes[i*cols:][:cols], s.scale[i*blocks:][:blocks], s.sum[i*blocks:][:blocks], &out)
				}
				near(t, "the plain version", out[:], want[i*rows+r:][:8], 1e-5)
			}
		}
	}
}

func TestInnerLoops(t *testing.T) {
	for range 200 {
		x, y, w := random(576, 5), random(576, 2), random(576, 1)
		pair := func(name string, fast, plain func(out []float32), n int, allowed float64) {
			t.Helper()
			a, b := make([]float32, n), make([]float32, n)
			fast(a)
			plain(b)
			near(t, name, a, b, allowed)
		}
		pair("norm", func(o []float32) { rmsNorm(o, x, w, 1e-5) }, func(o []float32) { plainNorm(o, x, w, 1e-5) }, 576, 1e-5)
		pair("add", func(o []float32) { copy(o, x); add(o, y) }, func(o []float32) { copy(o, x); plainAdd(o, y) }, 576, 0)
		pair("swiglu", func(o []float32) { copy(o, x); swiGLU(o, y) }, func(o []float32) { copy(o, x); plainSwiGLU(o, y) }, 576, 1e-5)
		pair("softmax", func(o []float32) { copy(o, x); softmax(o[:128]) }, func(o []float32) { copy(o, x); plainSoftmax(o[:128]) }, 576, 1e-5)
		q, keys := random(64, 1), random(64*PageLength, 1)
		small := func(o []float32, f func(x []float32, to []int8, scale, sum []float32, count []int32)) {
			to, count := make([]int8, 576), make([]int32, 18)
			f(x, to, o[576:594], o[594:612], count)
			for i, v := range to {
				o[i] = float32(v)
			}
			for i, v := range count {
				o[612+i] = float32(v)
			}
		}
		pair("quantize", func(o []float32) { small(o, quantize) }, func(o []float32) { small(o, plainQuantize) }, 630, 1e-6)
		pair("scores", func(o []float32) { scores(q, keys, (*[PageLength]float32)(o), 0.125) },
			func(o []float32) { plainScores(q, keys, (*[PageLength]float32)(o), 0.125) }, PageLength, 1e-5)
		pair("blend", func(o []float32) { copy(o, q); blend(o, keys, (*[PageLength]float32)(w)) },
			func(o []float32) { copy(o, q); plainBlend(o, keys, (*[PageLength]float32)(w)) }, 64, 1e-5)
	}
}

func TestSoftmaxOfHugeScores(t *testing.T) {
	x := make([]float32, 32)
	x[0], x[1], x[2] = 1000, -1000, 999
	softmax(x)
	if math.Abs(float64(x[0])-0.7310586) > 1e-5 || math.Abs(float64(x[2])-0.2689414) > 1e-5 || x[1] > 1e-30 {
		t.Error(x)
	}
}
