//go:build goexperiment.simd

package model

import (
	"simd/archsimd"
	"unsafe"
)

// Fast says whether the fast inner loops work on this processor.
var Fast = archsimd.X86.AVX2() && archsimd.X86.FMA()

func narrow() {
	if Fast {
		archsimd.ClearAVXUpperBits()
	}
}

// four spreads 4 small numbers over the whole register, so that they meet the weights of all 8 rows.
func four(p unsafe.Pointer) archsimd.Int8x32 {
	return archsimd.BroadcastUint32x8(*(*uint32)(p)).ReshapeToUint8s().BitsToInt8()
}

// block multiplies 8 rows of 32 weights with 4 bits, and adds up each row. No sum can get bigger than 8 × 2 × 15 × 127, so 16 bits are enough.
func block(w, x unsafe.Pointer) archsimd.Int32x8 {
	low := archsimd.BroadcastUint8x32(15)
	var t archsimd.Int16x16
	for g := 0; g < 4; g++ {
		both := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(w, 32*g)))
		a, b := both.And(low), both.ReshapeToUint16s().ShiftAllRight(4).ReshapeToUint8s().And(low)
		t = t.Add(a.DotProductPairsSaturated(four(unsafe.Add(x, 8*g)))).Add(b.DotProductPairsSaturated(four(unsafe.Add(x, 8*g+4))))
	}
	return t.DotProductPairs(archsimd.BroadcastInt16x16(1))
}

func mul4(strip []float32, x []int8, scale, sum []float32, out *[8]float32) {
	if !Fast {
		plainMul4(strip, x, scale, sum, out)
		return
	}
	strip, x, sum = strip[:len(scale)*48], x[:len(scale)*32], sum[:len(scale)]
	var total archsimd.Float32x8
	for b := range scale {
		p := unsafe.Pointer(&strip[b*48])
		t := block(unsafe.Add(p, 64), unsafe.Pointer(&x[b*32])).ConvertToFloat32()
		total = archsimd.LoadFloat32x8Array((*[8]float32)(p)).Mul(archsimd.BroadcastFloat32x8(scale[b])).MulAdd(t, total)
		total = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p, 32))).MulAdd(archsimd.BroadcastFloat32x8(sum[b]), total)
	}
	total.StoreArray(out)
	narrow()
}

func mul8(strip []float32, x []int8, scale []float32, count []int32, out *[8]float32) {
	if !Fast {
		plainMul8(strip, x, scale, count, out)
		return
	}
	strip, x, count = strip[:len(scale)*72], x[:len(scale)*32], count[:len(scale)]
	var total archsimd.Float32x8
	for b := range scale {
		p, q := unsafe.Pointer(&strip[b*72]), unsafe.Pointer(&x[b*32])
		t := block(unsafe.Add(p, 160), q).ShiftAllLeft(4).Add(block(unsafe.Add(p, 32), q)).Sub(archsimd.BroadcastInt32x8(count[b] * 128))
		total = archsimd.LoadFloat32x8Array((*[8]float32)(p)).Mul(archsimd.BroadcastFloat32x8(scale[b])).MulAdd(t.ConvertToFloat32(), total)
	}
	total.StoreArray(out)
	narrow()
}
