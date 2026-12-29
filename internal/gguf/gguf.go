// Package gguf reads the file format that small language models are shared in.
//
// A file holds some facts about the model (how many layers, which words it knows) and then its numbers, called tensors.
package gguf

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// Kind says how the numbers of a tensor are stored.
type Kind uint32

// The kinds that this program can read.
const (
	F32 Kind = 0
	F16 Kind = 1
	Q41 Kind = 3 // blocks of 32 numbers with 4 bits each, behind a factor and a lowest value
	Q80 Kind = 8 // blocks of 32 numbers with 8 bits each, behind a factor
)

// Tensor is a table of numbers, still in the form that the file has.
type Tensor struct {
	Name string
	Dims []int // the length of a row comes first
	Kind Kind
	Data []byte
}

// File is a model file.
type File struct {
	Facts   map[string]any
	Tensors map[string]*Tensor
}

type reader struct {
	data []byte
	at   int
	err  error
}

func (r *reader) take(n int) []byte {
	if r.err != nil || n < 0 || n > len(r.data)-r.at {
		if r.err == nil {
			r.err = errors.New("the file ends too early")
		}
		return nil
	}
	b := r.data[r.at : r.at+n]
	r.at += n
	return b
}

func (r *reader) u32() uint32 {
	if b := r.take(4); b != nil {
		return binary.LittleEndian.Uint32(b)
	}
	return 0
}

func (r *reader) u64() uint64 {
	if b := r.take(8); b != nil {
		return binary.LittleEndian.Uint64(b)
	}
	return 0
}

// count reads a number of things that need at least size bytes each, so that a broken file can't ask for endless memory.
func (r *reader) count(size int) int {
	n := r.u64()
	if r.err == nil && n > uint64((len(r.data)-r.at)/size) {
		r.err = errors.New("the file promises more than it holds")
	}
	if r.err != nil {
		return 0
	}
	return int(n)
}

func (r *reader) text() string { return string(r.take(r.count(1))) }

func (r *reader) value(kind uint32) any {
	switch kind {
	case 0:
		return int64(first(r.take(1)))
	case 1:
		return int64(int8(first(r.take(1))))
	case 2, 3:
		b := r.take(2)
		if b == nil {
			return nil
		}
		if kind == 2 {
			return int64(binary.LittleEndian.Uint16(b))
		}
		return int64(int16(binary.LittleEndian.Uint16(b)))
	case 4:
		return int64(r.u32())
	case 5:
		return int64(int32(r.u32()))
	case 6:
		return float64(math.Float32frombits(r.u32()))
	case 7:
		return first(r.take(1)) != 0
	case 8:
		return r.text()
	case 9:
		kind := r.u32()
		if kind == 9 {
			r.err = errors.New("lists inside lists aren't supported")
			return nil
		}
		n := r.count(1)
		if kind == 8 {
			list := make([]string, 0, n)
			for i := 0; i < n && r.err == nil; i++ {
				list = append(list, r.text())
			}
			return list
		}
		list := make([]any, 0, n)
		for i := 0; i < n && r.err == nil; i++ {
			list = append(list, r.value(kind))
		}
		return list
	case 10, 11:
		return int64(r.u64())
	case 12:
		return math.Float64frombits(r.u64())
	}
	r.err = fmt.Errorf("unknown kind of value %d", kind)
	return nil
}

func first(b []byte) byte {
	if len(b) == 0 {
		return 0
	}
	return b[0]
}

// size is the number of bytes that n numbers need, or 0 if this program can't read them.
func (k Kind) size(n int) int {
	switch k {
	case F32:
		return n * 4
	case F16:
		return n * 2
	case Q41:
		return n / 32 * 20
	case Q80:
		return n / 32 * 34
	}
	return 0
}

// Read reads a model file. The tensors point into data, nothing is copied.
func Read(data []byte) (*File, error) {
	r := &reader{data: data}
	if string(r.take(4)) != "GGUF" {
		return nil, errors.New("this isn't a GGUF file")
	}
	if v := r.u32(); v != 2 && v != 3 {
		return nil, fmt.Errorf("GGUF version %d isn't supported", v)
	}
	tensors, facts := r.count(24), r.count(12)
	f := &File{Facts: map[string]any{}, Tensors: map[string]*Tensor{}}
	for i := 0; i < facts && r.err == nil; i++ {
		name := r.text()
		f.Facts[name] = r.value(r.u32())
	}
	type place struct {
		*Tensor
		at uint64
	}
	var list []place
	for i := 0; i < tensors && r.err == nil; i++ {
		t := &Tensor{Name: r.text()}
		n := r.u32()
		if n > 4 {
			return nil, fmt.Errorf("%s has %d dimensions", t.Name, n)
		}
		for range n {
			t.Dims = append(t.Dims, int(min(r.u64(), 1<<40)))
		}
		t.Kind = Kind(r.u32())
		list = append(list, place{t, r.u64()})
	}
	if r.err != nil {
		return nil, r.err
	}
	step := 32
	if a, ok := f.Facts["general.alignment"].(int64); ok && a > 0 && a <= 1<<16 {
		step = int(a)
	}
	start := (r.at + step - 1) / step * step
	for _, t := range list {
		n := 1
		for _, d := range t.Dims {
			if d <= 0 || n > 1<<40/d {
				return nil, fmt.Errorf("%s has an impossible size", t.Name)
			}
			n *= d
		}
		size := t.Kind.size(n)
		if size == 0 {
			return nil, fmt.Errorf("%s is stored in a way (%d) that this program can't read. Use a file with F32, F16, Q8_0 or Q4_1", t.Name, t.Kind)
		}
		if start > len(data) || t.at > uint64(len(data)-start) || size > len(data)-start-int(t.at) {
			return nil, fmt.Errorf("the file ends before %s does", t.Name)
		}
		t.Data = data[start+int(t.at):][:size]
		f.Tensors[t.Name] = t.Tensor
	}
	return f, nil
}

// Int returns a whole number from the facts, or 0.
func (f *File) Int(name string) int {
	n, _ := f.Facts[name].(int64)
	return int(n)
}

// Float returns a number from the facts, or 0.
func (f *File) Float(name string) float64 {
	n, _ := f.Facts[name].(float64)
	return n
}

// Text returns a text from the facts, or "".
func (f *File) Text(name string) string {
	s, _ := f.Facts[name].(string)
	return s
}

// Half turns a number with 16 bits into one with 32.
func Half(b []byte) float32 {
	x := uint32(binary.LittleEndian.Uint16(b))
	sign, exp, frac := x>>15<<31, x>>10&31, x&1023
	switch {
	case exp == 31:
		return math.Float32frombits(sign | 255<<23 | frac<<13)
	case exp == 0: // so small that the usual form can't hold it
		f := float32(frac) / (1 << 24)
		if sign != 0 {
			f = -f
		}
		return f
	}
	return math.Float32frombits(sign | (exp+112)<<23 | frac<<13)
}
