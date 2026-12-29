//go:build goexperiment.simd

package model

import "simd/archsimd"

func mulLow(a, b archsimd.Int8x16) archsimd.Int16x8  { return a.MulWidenLo(b) }
func mulHigh(a, b archsimd.Int8x16) archsimd.Int16x8 { return a.MulWidenHi(b) }

// fours adds up each 4 numbers of a, and then of b.
func fours(a, b archsimd.Int16x8) archsimd.Int32x4 {
	pairs := func(x archsimd.Int16x8) archsimd.Int32x4 {
		w := x.ToBits().ReshapeToUint32s().BitsToInt32()
		return w.ShiftAllLeft(16).ShiftAllRight(16).Add(w.ShiftAllRight(16))
	}
	p, q := pairs(a).ToBits().ReshapeToUint64s(), pairs(b).ToBits().ReshapeToUint64s()
	// [p0 p1 p2 p3] and [q0 q1 q2 q3] become [p0+p1 p2+p3 q0+q1 q2+q3]
	s := p.ReshapeToUint32s().Add(p.ShiftAllRight(32).ReshapeToUint32s())
	t := q.ReshapeToUint32s().Add(q.ShiftAllRight(32).ReshapeToUint32s())
	first := archsimd.LoadInt8x16Array(&[16]int8{0, 1, 2, 3, 8, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1})
	second := archsimd.LoadInt8x16Array(&[16]int8{-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 8, 9, 10, 11})
	return s.ReshapeToUint8s().BitsToInt8().LookupOrZero(first).Or(t.ReshapeToUint8s().BitsToInt8().LookupOrZero(second)).
		ToBits().ReshapeToUint32s().BitsToInt32()
}
