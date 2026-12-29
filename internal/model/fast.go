//go:build goexperiment.simd && (amd64 || arm64 || wasm)

package model

import (
	"math"
	"simd"
)

// These loops work on as many numbers at once as the processor can, without knowing how many that is.

//
// Most processors slow down badly when ordinary arithmetic follows wide instructions, so each of them ends with narrow().

func add(x, y []float32) {
	n := simd.BroadcastFloat32s(0).Len()
	for ; len(x) >= n && len(y) >= n; x, y = x[n:], y[n:] {
		simd.LoadFloat32s(x).Add(simd.LoadFloat32s(y)).Store(x)
	}
	narrow()
	plainAdd(x, y)
}

func rmsNorm(out, x, weight []float32, epsilon float32) {
	total := simd.BroadcastFloat32s(0)
	n := total.Len()
	if len(x)%n != 0 {
		plainNorm(out, x, weight, epsilon)
		return
	}
	for i := 0; i < len(x); i += n {
		v := simd.LoadFloat32s(x[i:])
		total = v.MulAdd(v, total)
	}
	s := simd.BroadcastFloat32s(float32(1 / math.Sqrt(float64(sum(total))/float64(len(x))+float64(epsilon))))
	for i := 0; i < len(x); i += n {
		simd.LoadFloat32s(x[i:]).Mul(s).Mul(simd.LoadFloat32s(weight[i:])).Store(out[i:])
	}
	narrow()
}

func sum(x simd.Float32s) float32 {
	var list [64]float32
	n := x.Len()
	x.Store(list[:])
	narrow()
	t := float32(0)
	for _, v := range list[:n] {
		t += v
	}
	return t
}

func scores(q, keys []float32, out *[PageLength]float32, scale float32) {
	s := simd.BroadcastFloat32s(scale)
	n := s.Len()
	if n > PageLength/2 || len(q)%2 != 0 {
		plainScores(q, keys, out, scale)
		return
	}
	for t := 0; t < PageLength; t += 2 * n {
		a, b := simd.BroadcastFloat32s(0), simd.BroadcastFloat32s(0)
		c, d := a, a // the sums of the odd numbers. With two sums each, no addition has to wait for the one before
		k := keys
		for i := 0; i < len(q); i += 2 {
			u, v := simd.BroadcastFloat32s(q[i]), simd.BroadcastFloat32s(q[i+1])
			row := k[:2*PageLength]
			a = u.MulAdd(simd.LoadFloat32s(row[t:]), a)
			b = u.MulAdd(simd.LoadFloat32s(row[t+n:]), b)
			c = v.MulAdd(simd.LoadFloat32s(row[PageLength+t:]), c)
			d = v.MulAdd(simd.LoadFloat32s(row[PageLength+t+n:]), d)
			k = k[2*PageLength:]
		}
		a.Add(c).Mul(s).Store(out[t:])
		b.Add(d).Mul(s).Store(out[t+n:])
	}
	narrow()
}

func blend(out, values []float32, how *[PageLength]float32) {
	n := simd.BroadcastFloat32s(0).Len()
	if len(out)%(2*n) != 0 {
		plainBlend(out, values, how)
		return
	}
	for i := 0; i < len(out); i += 2 * n {
		a, b := simd.LoadFloat32s(out[i:]), simd.LoadFloat32s(out[i+n:])
		for t, p := range how {
			p, v := simd.BroadcastFloat32s(p), values[t*len(out)+i:]
			a = p.MulAdd(simd.LoadFloat32s(v), a)
			b = p.MulAdd(simd.LoadFloat32s(v[n:]), b)
		}
		a.Store(out[i:])
		b.Store(out[i+n:])
	}
	narrow()
}

// quantize rounds numbers to 8 bits, relative to the biggest of each 32.
func quantize(x []float32, to []int8, scale, sum []float32, count []int32) {
	n := simd.BroadcastFloat32s(0).Len()
	if n > 32 {
		plainQuantize(x, to, scale, sum, count)
		return
	}
	var list [32]float32
	var bits [32]uint32
	for b := range scale {
		in, out := x[b*32:][:32], to[b*32:][:32]
		most := simd.LoadFloat32s(in).Abs()
		for i := n; i < 32; i += n {
			most = most.Max(simd.LoadFloat32s(in[i:]).Abs())
		}
		most.Store(list[:])
		narrow()
		s := float32(0)
		for _, v := range list[:n] {
			if v > s {
				s = v
			}
		}
		s /= 127
		turn := float32(0)
		if s > 0 {
			turn = 1 / s
		}
		by := simd.BroadcastFloat32s(turn)
		round := simd.BroadcastFloat32s(3 << 22) // after adding this, the last 8 bits of a number are its whole part
		for i := 0; i < 32; i += n {
			simd.LoadFloat32s(in[i:]).Mul(by).Add(round).ToBits().Store(bits[i:])
		}
		narrow()
		t := int32(0)
		for i, v := range bits {
			out[i] = int8(v)
			t += int32(int8(v))
		}
		scale[b], sum[b], count[b] = s, float32(t)*s, t
	}
}

// exponent holds what's needed to work out e to the power of x. That's split into a power of two, which is only a shift, and a small rest.
type exponent struct {
	low, high, log2, round, ln1, ln2 simd.Float32s
	c2, c3, c4, c5, c6, c7, one      simd.Float32s
	bias                             simd.Uint32s
}

func newExponent() exponent {
	f := simd.BroadcastFloat32s
	return exponent{f(-87), f(88), f(math.Log2E), f(3 << 22), f(-0.693359375), f(2.12194440e-4),
		f(1.9875691500e-4), f(1.3981999507e-3), f(8.3334519073e-3), f(4.1665795894e-2), f(1.6666665459e-1), f(5.0000001201e-1), f(1),
		simd.BroadcastUint32s(127)}
}

func (e *exponent) of(x simd.Float32s) simd.Float32s {
	x = x.Max(e.low).Min(e.high)
	power := x.MulAdd(e.log2, e.round) // adding this cuts off everything behind the point
	n := power.Sub(e.round)
	r := n.MulAdd(e.ln2, n.MulAdd(e.ln1, x))
	y := e.c2.MulAdd(r, e.c3).MulAdd(r, e.c4).MulAdd(r, e.c5).MulAdd(r, e.c6).MulAdd(r, e.c7).MulAdd(r, e.one).MulAdd(r, e.one)
	return y.Mul(power.ToBits().Add(e.bias).ShiftAllLeft(23).BitsToFloat32())
}

// softmax needs a length that's a multiple of 32.
func softmax(x []float32) {
	most := simd.BroadcastFloat32s(float32(math.Inf(-1)))
	n := most.Len()
	if len(x)%n != 0 {
		plainSoftmax(x)
		return
	}
	for i := 0; i < len(x); i += n {
		most = most.Max(simd.LoadFloat32s(x[i:]))
	}
	var list [64]float32
	most.Store(list[:])
	narrow()
	m := list[0]
	for _, v := range list[:n] {
		if v > m {
			m = v
		}
	}
	e, top, total := newExponent(), simd.BroadcastFloat32s(m), simd.BroadcastFloat32s(0)
	for i := 0; i < len(x); i += n {
		v := e.of(simd.LoadFloat32s(x[i:]).Sub(top))
		total = total.Add(v)
		v.Store(x[i:])
	}
	by := simd.BroadcastFloat32s(1 / sum(total))
	for i := 0; i < len(x); i += n {
		simd.LoadFloat32s(x[i:]).Mul(by).Store(x[i:])
	}
	narrow()
}

func swiGLU(x, y []float32) {
	e, zero := newExponent(), simd.BroadcastFloat32s(0)
	n := zero.Len()
	for ; len(x) >= n && len(y) >= n; x, y = x[n:], y[n:] {
		v := simd.LoadFloat32s(x)
		v.Div(e.one.Add(e.of(zero.Sub(v)))).Mul(simd.LoadFloat32s(y)).Store(x)
	}
	narrow()
	plainSwiGLU(x, y)
}
