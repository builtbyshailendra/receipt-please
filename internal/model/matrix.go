package model

import (
	"fmt"
	"math"
	"sync/atomic"

	"github.com/builtbyshailendra/receipt-please/internal/gguf"
)

// A matrix is a table of weights with 4 or 8 bits each. It's cut into strips of 8 rows, and the weights of a strip lie next to each
// other in groups of 4, first those of row 1, then of row 2, and so on. That way 8 results are worked out at once.
//
// Each strip is a chain of blocks for 32 columns. A block with 4 bits has 8 factors, 8 lowest values, and then 128 bytes: the lower half
// of each 32 bytes is one group, the upper half the next. Weights with 8 bits are cut in two halves of 4 bits, so that the same inner
// loop works for them. The upper half has its sign removed by adding 8.
type matrix struct {
	rows, blocks int
	eight        bool // 8 bits
	data         []float32
	strip        int // numbers of 32 bits in a strip
}

func pack(t *gguf.Tensor) (*matrix, error) {
	cols, rows := t.Dims[0], t.Dims[1]
	m := &matrix{rows: (rows + 7) / 8 * 8, blocks: cols / 32}
	from, size := 20, 48
	switch t.Kind {
	case gguf.Q41:
	case gguf.Q80:
		m.eight, from, size = true, 34, 72
	default:
		return nil, fmt.Errorf("%s has to be stored as Q4_1 or Q8_0", t.Name)
	}
	if cols%32 != 0 {
		return nil, fmt.Errorf("%s has %d columns, which isn't a multiple of 32", t.Name, cols)
	}
	m.strip = m.blocks * size
	m.data = make([]float32, m.rows/8*m.strip)
	for r := range rows {
		for b := range m.blocks {
			in := t.Data[(r*m.blocks+b)*from:][:from]
			to := m.data[r/8*m.strip+b*size:][:size]
			to[r%8] = gguf.Half(in)
			put := func(half []byte, c int, w byte) { half[c/8*32+r%8*4+c%4] |= w << (c / 4 % 2 * 4) }
			if m.eight {
				low, high := bytes(to[8:], 128), bytes(to[40:], 128)
				for c, w := range in[2:] {
					put(low, c, w&15)
					put(high, c, w>>4^8)
				}
				continue
			}
			to[8+r%8] = gguf.Half(in[2:])
			for c := range 32 {
				put(bytes(to[16:], 128), c, in[4+c%16]>>(c/16*4)&15)
			}
		}
	}
	return m, nil
}

// floats reads a list of plain numbers.
func floats(t *gguf.Tensor) []float32 {
	list := make([]float32, t.Dims[0])
	for i := range list {
		if t.Kind == gguf.F16 {
			list[i] = gguf.Half(t.Data[2*i:])
		} else {
			b := t.Data[4*i:]
			list[i] = math.Float32frombits(uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24)
		}
	}
	return list
}

// quantized holds rows of numbers that were rounded to 8 bits, with a factor for every 32 of them.
type quantized struct {
	width int
	bytes []int8
	scale []float32
	sum   []float32 // of each 32 numbers
	count []int32   // the same, but of the small numbers
}

func (s *quantized) fit(rows, width int) {
	s.width = width
	if n := rows * width; cap(s.bytes) < n {
		s.bytes = make([]int8, n+n/4)
	}
	s.bytes = s.bytes[:rows*width]
	grow(&s.scale, rows*width/32)
	if grow(&s.sum, rows*width/32); cap(s.count) < len(s.sum) {
		s.count = make([]int32, cap(s.sum))
	}
	s.count = s.count[:len(s.sum)]
}

func (s *quantized) quantize(row int, x []float32) {
	blocks := s.width / 32
	quantize(x, s.bytes[row*s.width:][:s.width], s.scale[row*blocks:][:blocks], s.sum[row*blocks:][:blocks], s.count[row*blocks:][:blocks])
}

// mul multiplies the matrix with n rows. Each member of the team does its share of the strips.
func (m *matrix) mul(s *quantized, n int, out []float32, me, team int) {
	strips := m.rows / 8
	blocks := m.blocks
	for t := me * strips / team; t < (me+1)*strips/team; t++ {
		strip := m.data[t*m.strip:][:m.strip]
		for i := range n {
			to := (*[8]float32)(out[i*m.rows+t*8:])
			if m.eight {
				mul8(strip, s.bytes[i*s.width:][:s.width], s.scale[i*blocks:][:blocks], s.count[i*blocks:][:blocks], to)
			} else {
				mul4(strip, s.bytes[i*s.width:][:s.width], s.scale[i*blocks:][:blocks], s.sum[i*blocks:][:blocks], to)
			}
		}
	}
}

// team is a group of threads that walk through the same work side by side.
type team struct {
	size int
}

func newTeam(size int) *team { return &team{size: max(1, size)} }

// run lets everybody do the same work. When one calls together, it waits until all others have called it too.
func (t *team) run(work func(me int, together func())) {
	if t.size == 1 {
		work(0, func() {})
		return
	}
	var here, round atomic.Int32
	meet := func() {
		now := round.Load()
		if int(here.Add(1)) == t.size {
			here.Store(0)
			round.Add(1)
			return
		}
		for i := 0; round.Load() == now; i++ {
			pause(i)
		}
	}
	done := make(chan struct{}, t.size)
	for me := 1; me < t.size; me++ {
		go func() {
			work(me, meet)
			done <- struct{}{}
		}()
	}
	work(0, meet)
	for range t.size - 1 {
		<-done
	}
}
