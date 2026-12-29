// Package tiny makes a model file with random weights, for tests. It has the shape of a real one, but fits into 100 kB and talks nonsense.
package tiny

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
)

type writer struct{ bytes.Buffer }

func (w *writer) put(v any) { binary.Write(w, binary.LittleEndian, v) }

func (w *writer) text(s string) {
	w.put(uint64(len(s)))
	w.WriteString(s)
}

func (w *writer) fact(name string, v any) {
	w.text(name)
	switch v := v.(type) {
	case int:
		w.put(uint32(4))
		w.put(uint32(v))
	case float64:
		w.put(uint32(6))
		w.put(float32(v))
	case string:
		w.put(uint32(8))
		w.text(v)
	case []string:
		w.put(uint32(9))
		w.put(uint32(8))
		w.put(uint64(len(v)))
		for _, s := range v {
			w.text(s)
		}
	case []int32:
		w.put(uint32(9))
		w.put(uint32(5))
		w.put(uint64(len(v)))
		w.put(v)
	}
}

// The model's sizes.
const (
	Size, Inner, Layers, Heads, Shared, Longest = 64, 128, 2, 4, 2, 512
	Words                                       = 256 + 4 // each byte, "th", and the three special tokens
)

// File makes the file.
func File() []byte {
	r := rand.New(rand.NewPCG(1, 2))
	tokens := []string{"<|endoftext|>", "<|im_start|>", "<|im_end|>"}
	kinds := []int32{3, 3, 3}
	next := rune(256)
	for b := range 256 {
		x := rune(b)
		if !(b >= '!' && b <= '~' || b >= 0xa1 && b <= 0xac || b >= 0xae) {
			x, next = next, next+1
		}
		tokens, kinds = append(tokens, string(x)), append(kinds, 1)
	}
	tokens, kinds = append(tokens, "th"), append(kinds, 1)

	type tensor struct {
		name string
		dims []int
		kind uint32
		data []byte
	}
	half := func(b []byte, x float64) []byte { // only for sensible numbers
		bits := math.Float32bits(float32(x))
		return binary.LittleEndian.AppendUint16(b, uint16(bits>>16&0x8000|(bits>>23&255-112)<<10|bits>>13&1023))
	}
	var list []tensor
	table := func(name string, cols, rows int, eight bool) {
		t := tensor{name: name, dims: []int{cols, rows}, kind: 3}
		if eight {
			t.kind = 8
		}
		spread := 1 / math.Sqrt(float64(cols))
		for range cols * rows / 32 {
			n := 16
			if eight {
				t.data, n = half(t.data, 3*spread/127), 32
			} else {
				t.data = half(half(t.data, 6*spread/15), -3*spread)
			}
			for range n {
				t.data = append(t.data, byte(r.Uint32()))
			}
		}
		list = append(list, t)
	}
	line := func(name string) {
		t := tensor{name: name, dims: []int{Size}}
		for range Size {
			t.data = binary.LittleEndian.AppendUint32(t.data, math.Float32bits(1))
		}
		list = append(list, t)
	}
	table("token_embd.weight", Size, Words, true)
	line("output_norm.weight")
	for _, p := range []string{"blk.0.", "blk.1."} {
		line(p + "attn_norm.weight")
		line(p + "ffn_norm.weight")
		shared := Size / Heads * Shared
		table(p+"attn_q.weight", Size, Size, false)
		table(p+"attn_k.weight", Size, shared, false)
		table(p+"attn_v.weight", Size, shared, false)
		table(p+"attn_output.weight", Size, Size, false)
		table(p+"ffn_gate.weight", Size, Inner, false)
		table(p+"ffn_up.weight", Size, Inner, false)
		table(p+"ffn_down.weight", Inner, Size, false)
	}

	facts := []struct {
		name string
		v    any
	}{
		{"general.architecture", "llama"}, {"llama.embedding_length", Size}, {"llama.block_count", Layers}, {"llama.attention.head_count", Heads},
		{"llama.attention.head_count_kv", Shared}, {"llama.feed_forward_length", Inner}, {"llama.context_length", Longest},
		{"llama.attention.layer_norm_rms_epsilon", 1e-5}, {"llama.rope.freq_base", 10000.0},
		{"tokenizer.ggml.model", "gpt2"}, {"tokenizer.ggml.pre", "smollm"}, {"tokenizer.ggml.eos_token_id", 2},
		{"tokenizer.ggml.tokens", tokens}, {"tokenizer.ggml.token_type", kinds}, {"tokenizer.ggml.merges", []string{"t h"}},
	}
	w := &writer{}
	w.WriteString("GGUF")
	w.put(uint32(3))
	w.put(uint64(len(list)))
	w.put(uint64(len(facts)))
	for _, f := range facts {
		w.fact(f.name, f.v)
	}
	at := 0
	round := func(n int) int { return (n + 31) / 32 * 32 }
	for _, t := range list {
		w.text(t.name)
		w.put(uint32(len(t.dims)))
		for _, d := range t.dims {
			w.put(uint64(d))
		}
		w.put(t.kind)
		w.put(uint64(at))
		at = round(at + len(t.data))
	}
	for _, t := range list {
		w.Write(make([]byte, round(w.Len())-w.Len()))
		w.Write(t.data)
	}
	return w.Bytes()
}
