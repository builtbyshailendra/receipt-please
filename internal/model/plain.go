package model

import (
	"math"
	"runtime"
	"unsafe"
)

// pause waits a moment, and lets others run if it takes longer.
func pause(tries int) {
	if tries > 5000 {
		runtime.Gosched()
	}
}

func bytes(f []float32, n int) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), n) }

// These are the plain versions of the inner loops. The fast versions do the same for many numbers at once, and the tests compare them.

func plainDot(w []byte, x []int8, row int) int32 {
	t := int32(0)
	for c, v := range x[:32] {
		t += int32(w[c/8*32+row*4+c%4]>>(c/4%2*4)&15) * int32(v)
	}
	return t
}

func plainMul4(strip []float32, x []int8, scale, sum []float32, out *[8]float32) {
	clear(out[:])
	for b := range scale {
		block := strip[b*48:][:48]
		for r := range 8 {
			out[r] += float32(plainDot(bytes(block[16:], 128), x[b*32:], r))*block[r]*scale[b] + block[8+r]*sum[b]
		}
	}
}

func plainMul8(strip []float32, x []int8, scale []float32, count []int32, out *[8]float32) {
	clear(out[:])
	for b := range scale {
		block := strip[b*72:][:72]
		for r := range 8 {
			t := plainDot(bytes(block[8:], 128), x[b*32:], r) + 16*plainDot(bytes(block[40:], 128), x[b*32:], r) - 128*count[b]
			out[r] += float32(t) * block[r] * scale[b]
		}
	}
}

func plainQuantize(x []float32, to []int8, scale, sum []float32, count []int32) {
	for b := range scale {
		most := float32(0)
		for _, v := range x[b*32:][:32] {
			most = max(most, float32(math.Abs(float64(v))))
		}
		s := most / 127
		turn := float32(0)
		if s > 0 {
			turn = 1 / s
		}
		t := int32(0)
		for i, v := range x[b*32:][:32] {
			q := int8(math.RoundToEven(float64(v * turn)))
			to[b*32+i] = q
			t += int32(q)
		}
		scale[b], sum[b], count[b] = s, float32(t)*s, t
	}
}

func plainScores(q, keys []float32, out *[PageLength]float32, scale float32) {
	clear(out[:])
	for i, x := range q {
		for t, k := range keys[i*PageLength:][:PageLength] {
			out[t] += x * k
		}
	}
	for t := range out {
		out[t] *= scale
	}
}

func plainBlend(out, values []float32, how *[PageLength]float32) {
	for t, p := range how {
		for i, v := range values[t*len(out):][:len(out)] {
			out[i] += p * v
		}
	}
}

// plainSoftmax turns scores into shares that add up to one, in which a high score counts much more than a low one.
func plainSoftmax(x []float32) {
	most := float32(math.Inf(-1))
	for _, v := range x {
		most = max(most, v)
	}
	sum := float64(0)
	for i, v := range x {
		x[i] = float32(math.Exp(float64(v - most)))
		sum += float64(x[i])
	}
	for i := range x {
		x[i] = float32(float64(x[i]) / sum)
	}
}

// plainSwiGLU lets a number through if it's positive, and almost nothing if it's negative. Then it multiplies it with its partner.
func plainSwiGLU(x, y []float32) {
	for i, v := range x {
		x[i] = v / (1 + float32(math.Exp(float64(-v)))) * y[i]
	}
}

func plainAdd(x, y []float32) {
	for i := range x {
		x[i] += y[i]
	}
}

// plainNorm brings the numbers of a row to the same loudness, and then weighs them.
func plainNorm(out, x, weight []float32, epsilon float32) {
	sum := float64(0)
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	s := float32(1 / math.Sqrt(sum/float64(len(x))+float64(epsilon)))
	for i, v := range x {
		out[i] = v * s * weight[i]
	}
}
