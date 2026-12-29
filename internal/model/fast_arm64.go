//go:build goexperiment.simd

package model

import "simd/archsimd"

func mulLow(a, b archsimd.Int8x16) archsimd.Int16x8  { return a.MulWidenLo(b) }
func mulHigh(a, b archsimd.Int8x16) archsimd.Int16x8 { return a.HiToLo().MulWidenLo(b.HiToLo()) }

// fours adds up each 4 numbers of a, and then of b.
func fours(a, b archsimd.Int16x8) archsimd.Int32x4 {
	p := a.ConcatAddPairs(b)
	return p.ExtendLo4ToInt32().ConcatAddPairs(p.HiToLo().ExtendLo4ToInt32())
}
