//go:build !goexperiment.simd || !(amd64 || arm64 || wasm)

package model

// Fast says whether this program was built with the fast inner loops.
const Fast = false

func mul4(strip []float32, x []int8, scale, sum []float32, out *[8]float32) {
	plainMul4(strip, x, scale, sum, out)
}
func mul8(strip []float32, x []int8, scale []float32, count []int32, out *[8]float32) {
	plainMul8(strip, x, scale, count, out)
}
func quantize(x []float32, to []int8, scale, sum []float32, count []int32) {
	plainQuantize(x, to, scale, sum, count)
}
func scores(q, keys []float32, out *[PageLength]float32, scale float32) {
	plainScores(q, keys, out, scale)
}
func blend(out, values []float32, how *[PageLength]float32) { plainBlend(out, values, how) }
func softmax(x []float32)                                   { plainSoftmax(x) }
func swiGLU(x, y []float32)                                 { plainSwiGLU(x, y) }
func add(x, y []float32)                                    { plainAdd(x, y) }
func rmsNorm(out, x, weight []float32, epsilon float32)     { plainNorm(out, x, weight, epsilon) }
