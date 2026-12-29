// Package model runs a language model: tokens go in, and for each one comes out how likely every other token is to follow.
//
// It knows one family of models, the one that Llama, Mistral and SmolLM belong to.
package model

import (
	"errors"
	"fmt"
	"math"

	"github.com/builtbyshailendra/receipt-please/internal/gguf"
)

// Model is a model that's ready to run. It isn't changed by running, but only one Step can run at a time.
type Model struct {
	Size     int // numbers that stand for one token
	Layers   int
	Heads    int
	Shared   int // heads for keys and values. Several heads read the same ones
	Head     int // numbers in a head
	Inner    int
	Words    int
	Longest  int // tokens in a conversation
	epsilon  float32
	embed    []byte // the table that turns a token into numbers, as stored in the file
	out      *matrix
	last     []float32
	layers   []layer
	cos, sin []float32

	team   *team
	x, h   []float32 // what each token looks like right now, and its cleaned up version
	narrow quantized
	wide   quantized
	q, k   []float32
	v, a   []float32
	g, u   []float32
	logits []float32
	works  [][]float32
}

type layer struct {
	before, between []float32
	q, k, v, o      *matrix
	gate, up, down  *matrix
}

// PageLength is the number of tokens in a page of memory.
const PageLength = 32

// Page remembers 32 tokens of a conversation, for all layers.
type Page struct {
	keys, values []float32
}

// NewPage makes an empty page.
func (m *Model) NewPage() *Page {
	n := m.Layers * m.Shared * m.Head * PageLength
	return &Page{make([]float32, n), make([]float32, n)}
}

// PageBytes is the size of a page.
func (m *Model) PageBytes() int { return m.Layers * m.Shared * m.Head * PageLength * 8 }

// Row is one token of one conversation.
type Row struct {
	Token int
	At    int     // its position
	Pages []*Page // the memory of its conversation, up to and including this token
	Want  bool    // whether somebody wants to know what comes next
}

// New gets a model ready. It uses the given number of processors.
func New(f *gguf.File, processors int) (*Model, error) {
	kind := f.Text("general.architecture")
	if kind != "llama" {
		return nil, fmt.Errorf("the model is a %q, but this program only knows \"llama\"", kind)
	}
	m := &Model{Size: f.Int("llama.embedding_length"), Layers: f.Int("llama.block_count"), Heads: f.Int("llama.attention.head_count"),
		Shared: f.Int("llama.attention.head_count_kv"), Inner: f.Int("llama.feed_forward_length"), Longest: f.Int("llama.context_length"),
		epsilon: float32(f.Float("llama.attention.layer_norm_rms_epsilon"))}
	if m.Shared == 0 {
		m.Shared = m.Heads
	}
	if m.Size <= 0 || m.Heads <= 0 || m.Layers <= 0 || m.Inner <= 0 || m.Size%m.Heads != 0 || m.Heads%m.Shared != 0 {
		return nil, errors.New("the model file doesn't say how big the model is")
	}
	m.Head = m.Size / m.Heads
	if m.Longest <= 0 || m.Longest > 1<<17 || m.Head%8 != 0 {
		return nil, errors.New("this model has a shape that this program doesn't know")
	}
	var err error
	get := func(name string, dims ...int) *gguf.Tensor {
		t := f.Tensors[name]
		if err == nil && t == nil {
			err = fmt.Errorf("the model file has no %s", name)
		}
		if err == nil && (len(t.Dims) != len(dims) || t.Dims[0] != dims[0] || len(dims) > 1 && t.Dims[1] != dims[1]) {
			err = fmt.Errorf("%s has the size %v instead of %v", name, t.Dims, dims)
		}
		if err != nil {
			return nil
		}
		return t
	}
	weights := func(name string, in, out int) *matrix {
		t := get(name, in, out)
		if t == nil {
			return nil
		}
		packed, e := pack(t)
		if e != nil && err == nil {
			err = e
		}
		return packed
	}
	list := func(name string, n int) []float32 {
		if t := get(name, n); t != nil {
			return floats(t)
		}
		return nil
	}
	embed := f.Tensors["token_embd.weight"]
	if embed == nil || len(embed.Dims) != 2 || embed.Dims[0] != m.Size {
		return nil, errors.New("the model file has no list of words")
	}
	if embed.Kind != gguf.Q80 {
		return nil, errors.New("the words in the model file have to be stored as Q8_0")
	}
	m.embed, m.Words = embed.Data, embed.Dims[1]
	if f.Tensors["output.weight"] != nil {
		m.out = weights("output.weight", m.Size, m.Words)
	} else {
		m.out = weights("token_embd.weight", m.Size, m.Words)
	}
	m.last = list("output_norm.weight", m.Size)
	for i := range m.Layers {
		n := fmt.Sprintf("blk.%d.", i)
		shared := m.Shared * m.Head
		m.layers = append(m.layers, layer{
			before: list(n+"attn_norm.weight", m.Size), between: list(n+"ffn_norm.weight", m.Size),
			q: weights(n+"attn_q.weight", m.Size, m.Size), k: weights(n+"attn_k.weight", m.Size, shared), v: weights(n+"attn_v.weight", m.Size, shared),
			o: weights(n+"attn_output.weight", m.Size, m.Size), gate: weights(n+"ffn_gate.weight", m.Size, m.Inner),
			up: weights(n+"ffn_up.weight", m.Size, m.Inner), down: weights(n+"ffn_down.weight", m.Inner, m.Size)})
	}
	if err != nil {
		return nil, err
	}
	m.prepare(f.Float("llama.rope.freq_base"))
	m.team = newTeam(processors)
	m.works = make([][]float32, processors)
	return m, nil
}

// prepare works out the angles that tell the model how far apart two tokens are.
func (m *Model) prepare(base float64) {
	if base == 0 {
		base = 10000
	}
	half := m.Head / 2
	m.cos, m.sin = make([]float32, m.Longest*half), make([]float32, m.Longest*half)
	for at := range m.Longest {
		for i := range half {
			angle := float64(at) / math.Pow(base, float64(2*i)/float64(m.Head))
			m.cos[at*half+i], m.sin[at*half+i] = float32(math.Cos(angle)), float32(math.Sin(angle))
		}
	}
}

// rotate turns each head by the angle of its position.
func (m *Model) rotate(x []float32, at int) {
	half := m.Head / 2
	cos, sin := m.cos[at*half:][:half], m.sin[at*half:][:half]
	for ; len(x) >= m.Head; x = x[m.Head:] {
		h := x[:2*half]
		for i, c := range cos {
			s := sin[i]
			p, q := h[2*i], h[2*i+1]
			h[2*i], h[2*i+1] = p*c-q*s, p*s+q*c
		}
	}
}

func grow(s *[]float32, n int) []float32 {
	if cap(*s) < n {
		*s = make([]float32, n+n/4)
	}
	*s = (*s)[:n]
	return *s
}

// Step moves all rows one step forward, together. For each row that wants it, it returns the scores of all words.
// They stay valid until the next step.
func (m *Model) Step(rows []Row) [][]float32 {
	n := len(rows)
	if n == 0 {
		return nil
	}
	size, shared := m.Size, m.Shared*m.Head
	var want []int
	for i, r := range rows {
		if r.Want {
			want = append(want, i)
		}
	}
	x, h := grow(&m.x, n*size), grow(&m.h, n*size)
	q, k, v, a := grow(&m.q, n*size), grow(&m.k, n*shared), grow(&m.v, n*shared), grow(&m.a, n*size)
	g, u := grow(&m.g, n*m.Inner), grow(&m.u, n*m.Inner)
	logits := grow(&m.logits, len(want)*m.out.rows)
	m.narrow.fit(n, size)
	m.wide.fit(n, m.Inner)
	longest := 0
	for _, r := range rows {
		longest = max(longest, r.At+1)
	}
	m.team.run(func(me int, together func()) {
		from, to := me*n/m.team.size, (me+1)*n/m.team.size
		work := grow(&m.works[me], max(to-from, min(n, 4*m.team.size))*m.Heads/m.Shared*pagesFor(longest)*PageLength)
		for i := from; i < to; i++ {
			m.lookup(rows[i].Token, x[i*size:][:size])
		}
		for l := range m.layers {
			y := &m.layers[l]
			for i := from; i < to; i++ {
				rmsNorm(h[i*size:][:size], x[i*size:][:size], y.before, m.epsilon)
				m.narrow.quantize(i, h[i*size:][:size])
			}
			together()
			y.q.mul(&m.narrow, n, q, me, m.team.size)
			y.k.mul(&m.narrow, n, k, me, m.team.size)
			y.v.mul(&m.narrow, n, v, me, m.team.size)
			together()
			for i := from; i < to; i++ {
				m.rotate(q[i*size:][:size], rows[i].At)
				m.rotate(k[i*shared:][:shared], rows[i].At)
				m.remember(rows[i], l, k[i*shared:][:shared], v[i*shared:][:shared])
			}
			together()             // now everybody can look back at everybody
			if n < 4*m.team.size { // so few rows that sharing them out would be unfair. Share out the heads instead
				m.attend(rows, l, me*m.Shared/m.team.size, (me+1)*m.Shared/m.team.size, q, a, work)
				together()
			} else {
				m.attend(rows[from:to], l, 0, m.Shared, q[from*size:], a[from*size:], work)
			}
			for i := from; i < to; i++ {
				m.narrow.quantize(i, a[i*size:][:size])
			}
			together()
			y.o.mul(&m.narrow, n, a, me, m.team.size)
			together()
			for i := from; i < to; i++ {
				at := x[i*size:][:size]
				add(at, a[i*size:][:size])
				rmsNorm(h[i*size:][:size], at, y.between, m.epsilon)
				m.narrow.quantize(i, h[i*size:][:size])
			}
			together()
			y.gate.mul(&m.narrow, n, g, me, m.team.size)
			y.up.mul(&m.narrow, n, u, me, m.team.size)
			together()
			for i := from; i < to; i++ {
				swiGLU(g[i*m.Inner:][:m.Inner], u[i*m.Inner:][:m.Inner])
				m.wide.quantize(i, g[i*m.Inner:][:m.Inner])
			}
			together()
			y.down.mul(&m.wide, n, h, me, m.team.size)
			together()
			for i := from; i < to; i++ {
				add(x[i*size:][:size], h[i*size:][:size])
			}
		}
		together()
		for j, i := range want {
			if j%m.team.size == me {
				rmsNorm(h[j*size:][:size], x[i*size:][:size], m.last, m.epsilon)
				m.narrow.quantize(j, h[j*size:][:size])
			}
		}
		together()
		m.out.mul(&m.narrow, len(want), logits, me, m.team.size)
	})
	scores := make([][]float32, len(want))
	for i := range scores {
		scores[i] = logits[i*m.out.rows:][:m.Words]
	}
	return scores
}

// remember writes the keys and values of a row into its page. Keys are stored sideways, one number of all 32 tokens after the other,
// so that 32 tokens can be compared at once.
func (m *Model) remember(r Row, l int, k, v []float32) {
	p, at := r.Pages[r.At/PageLength], r.At%PageLength
	size := m.Head * PageLength
	for s := range m.Shared {
		start := (l*m.Shared + s) * size
		keys := p.keys[start:][:size]
		for i, x := range k[s*m.Head:][:m.Head] {
			keys[i*PageLength+at] = x
		}
		copy(p.values[start+at*m.Head:][:m.Head], v[s*m.Head:][:m.Head])
	}
}

func pagesFor(tokens int) int { return (tokens + PageLength - 1) / PageLength }

// attend lets rows look back at everything before them.
//
// Most of the time goes into getting keys and values out of the slow main memory. So this goes page by page, and lets all rows and all heads
// that need a page use it while it's close. The heads that share their keys and values are a group. This does the groups in a range.
func (m *Model) attend(rows []Row, l, from, to int, q, out, work []float32) {
	size, each := m.Head*PageLength, m.Heads/m.Shared
	scale := float32(1 / math.Sqrt(float64(m.Head)))
	longest := 0
	for _, r := range rows {
		longest = max(longest, r.At+1)
	}
	pages, room := pagesFor(longest), pagesFor(longest)*PageLength
	for s := from; s < to; s++ {
		for i := range rows {
			clear(out[i*m.Size+s*each*m.Head:][:each*m.Head])
		}
		start := (l*m.Shared + s) * size
		for p := range pages {
			for i, r := range rows {
				if p*PageLength > r.At {
					continue
				}
				keys := r.Pages[p].keys[start:][:size]
				for h := range each {
					scores(q[i*m.Size+(s*each+h)*m.Head:][:m.Head], keys, (*[PageLength]float32)(work[(i*each+h)*room+p*PageLength:]), scale)
				}
			}
		}
		for i, r := range rows {
			for h := range each {
				w := work[(i*each+h)*room:][:pagesFor(r.At+1)*PageLength]
				for i := r.At + 1; i < len(w); i++ { // the rest of the last page hasn't been written yet
					w[i] = -1e30
				}
				softmax(w)
			}
		}
		for p := range pages {
			for i, r := range rows {
				if p*PageLength > r.At {
					continue
				}
				values := r.Pages[p].values[start:][:size]
				for h := range each {
					blend(out[i*m.Size+(s*each+h)*m.Head:][:m.Head], values, (*[PageLength]float32)(work[(i*each+h)*room+p*PageLength:]))
				}
			}
		}
	}
}

// lookup finds the numbers that stand for a token.
func (m *Model) lookup(token int, x []float32) {
	block := m.embed[token*m.Size/32*34:]
	for i := 0; i < m.Size; i += 32 {
		s := gguf.Half(block)
		for j, w := range block[2:34] {
			x[i+j] = s * float32(int8(w))
		}
		block = block[34:]
	}
}
