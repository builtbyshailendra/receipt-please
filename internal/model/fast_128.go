//go:build goexperiment.simd && (arm64 || wasm)

package model

import (
	"simd/archsimd"
	"unsafe"
)

// Fast says whether the fast inner loops work on this processor.
const Fast = true

func narrow() {} // these processors only have one kind of vector

// half multiplies 4 of the 8 rows of a block, and adds up each row. w points to the first 16 of each 32 bytes, or to the second.
func half(w, x unsafe.Pointer) archsimd.Int32x4 {
	low := archsimd.BroadcastUint8x16(15)
	var a, b archsimd.Int16x8 // two rows each
	for g := 0; g < 4; g++ {
		both := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(w, 32*g)))
		p, q := both.And(low).BitsToInt8(), both.ReshapeToUint16s().ShiftAllRight(4).ReshapeToUint8s().And(low).BitsToInt8()
		u := archsimd.BroadcastUint32x4(*(*uint32)(unsafe.Add(x, 8*g))).ReshapeToUint8s().BitsToInt8()
		v := archsimd.BroadcastUint32x4(*(*uint32)(unsafe.Add(x, 8*g+4))).ReshapeToUint8s().BitsToInt8()
		a = a.Add(mulLow(p, u)).Add(mulLow(q, v))
		b = b.Add(mulHigh(p, u)).Add(mulHigh(q, v))
	}
	return fours(a, b)
}

func mul4(strip []float32, x []int8, scale, sum []float32, out *[8]float32) {
	strip, x, sum = strip[:len(scale)*48], x[:len(scale)*32], sum[:len(scale)]
	for h := range 2 {
		var total archsimd.Float32x4
		for b := range scale {
			p := unsafe.Pointer(&strip[b*48+h*4])
			t := half(unsafe.Add(p, 64), unsafe.Pointer(&x[b*32])).ConvertToFloat32()
			t = t.Mul(archsimd.LoadFloat32x4Array((*[4]float32)(p))).Mul(archsimd.BroadcastFloat32x4(scale[b]))
			total = total.Add(t).Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(p, 32))).Mul(archsimd.BroadcastFloat32x4(sum[b])))
		}
		total.StoreArray((*[4]float32)(out[h*4:]))
	}
}

func mul8(strip []float32, x []int8, scale []float32, count []int32, out *[8]float32) {
	strip, x, count = strip[:len(scale)*72], x[:len(scale)*32], count[:len(scale)]
	for h := range 2 {
		var total archsimd.Float32x4
		for b := range scale {
			p, q := unsafe.Pointer(&strip[b*72+h*4]), unsafe.Pointer(&x[b*32])
			t := half(unsafe.Add(p, 160), q).ShiftAllLeft(4).Add(half(unsafe.Add(p, 32), q)).Sub(archsimd.BroadcastInt32x4(count[b] * 128))
			total = total.Add(t.ConvertToFloat32().Mul(archsimd.LoadFloat32x4Array((*[4]float32)(p))).Mul(archsimd.BroadcastFloat32x4(scale[b])))
		}
		total.StoreArray((*[4]float32)(out[h*4:]))
	}
}
