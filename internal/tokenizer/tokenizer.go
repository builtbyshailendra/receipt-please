// Package tokenizer cuts text into the pieces that a language model reads and writes, called tokens.
package tokenizer

import (
	"errors"
	"fmt"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"github.com/builtbyshailendra/receipt-please/internal/gguf"
)

// Tokenizer knows all the tokens of a model.
type Tokenizer struct {
	tokens  []string
	raw     [][]byte // the bytes that each token stands for
	ids     map[string]int
	ranks   map[[2]string]int
	special map[int]bool
	digits  bool // every digit is a token of its own

	// End is the token that says "I'm done".
	End int

	mu   sync.Mutex
	seen map[string][]int // words that were cut before
}

// letters gives every byte a visible letter, because that's how these models write their tokens down.
var letters, bytesOf = func() (to [256]rune, from map[rune]byte) {
	from = map[rune]byte{}
	next := rune(256)
	for b := range 256 {
		r := rune(b)
		if !(b >= '!' && b <= '~' || b >= 0xa1 && b <= 0xac || b >= 0xae) {
			r, next = next, next+1
		}
		to[b], from[r] = r, byte(b)
	}
	return
}()

// New reads the tokens from a model file.
func New(f *gguf.File) (*Tokenizer, error) {
	if m := f.Text("tokenizer.ggml.model"); m != "gpt2" {
		return nil, fmt.Errorf("the model cuts words in a way (%q) that this program doesn't know", m)
	}
	t := &Tokenizer{ids: map[string]int{}, ranks: map[[2]string]int{}, special: map[int]bool{}, seen: map[string][]int{},
		End: f.Int("tokenizer.ggml.eos_token_id"), digits: f.Text("tokenizer.ggml.pre") == "smollm"}
	t.tokens, _ = f.Facts["tokenizer.ggml.tokens"].([]string)
	merges, _ := f.Facts["tokenizer.ggml.merges"].([]string)
	kinds, _ := f.Facts["tokenizer.ggml.token_type"].([]any)
	if len(t.tokens) == 0 || len(merges) == 0 {
		return nil, errors.New("the model file has no list of words")
	}
	for i, text := range t.tokens {
		t.ids[text] = i
		if i < len(kinds) && kinds[i] != int64(1) {
			t.special[i] = true
			t.raw = append(t.raw, nil)
			continue
		}
		var b []byte
		for _, r := range text {
			if x, ok := bytesOf[r]; ok {
				b = append(b, x)
			} else {
				b = utf8.AppendRune(b, r)
			}
		}
		t.raw = append(t.raw, b)
	}
	for i, m := range merges {
		if a, b, ok := strings.Cut(m, " "); ok {
			t.ranks[[2]string{a, b}] = i
		}
	}
	return t, nil
}

// Len is the number of tokens.
func (t *Tokenizer) Len() int { return len(t.tokens) }

// Bytes is the text of a token. Tokens that aren't text, such as the end, have none.
func (t *Tokenizer) Bytes(id int) []byte {
	if id < 0 || id >= len(t.raw) {
		return nil
	}
	return t.raw[id]
}

// Encode turns text into tokens. It never produces special tokens, so a user can't fake the start of somebody else's message.
func (t *Tokenizer) Encode(text string) []int {
	var ids []int
	for _, word := range split(text, t.digits) {
		ids = append(ids, t.word(word)...)
	}
	return ids
}

func (t *Tokenizer) word(s string) []int {
	t.mu.Lock()
	ids, ok := t.seen[s]
	t.mu.Unlock()
	if ok {
		return ids
	}
	var parts []string
	for _, b := range []byte(s) {
		parts = append(parts, string(letters[b]))
	}
	for len(parts) > 1 { // glue the pair that was seen most often, again and again
		best, at := len(t.ranks), -1
		for i := range parts[1:] {
			if r, ok := t.ranks[[2]string{parts[i], parts[i+1]}]; ok && r < best {
				best, at = r, i
			}
		}
		if at < 0 {
			break
		}
		a, b := parts[at], parts[at+1]
		glued := parts[:0:0]
		for i := 0; i < len(parts); i++ {
			if i+1 < len(parts) && parts[i] == a && parts[i+1] == b {
				glued = append(glued, a+b)
				i++
			} else {
				glued = append(glued, parts[i])
			}
		}
		parts = glued
	}
	for _, p := range parts {
		if id, ok := t.ids[p]; ok {
			ids = append(ids, id)
		} else {
			ids = append(ids, 0)
		}
	}
	t.mu.Lock()
	if len(t.seen) > 1<<16 { // don't keep words forever
		t.seen = map[string][]int{}
	}
	t.seen[s] = ids
	t.mu.Unlock()
	return ids
}

// split cuts text into words the way the model saw it in training: a space belongs to the word behind it.
func split(text string, digits bool) []string {
	var words []string
	if digits {
		start := 0
		for i, r := range text {
			if unicode.IsNumber(r) {
				words = append(words, split(text[start:i], false)...)
				start = i + utf8.RuneLen(r)
				words = append(words, text[i:start])
			}
		}
		return append(words, split(text[start:], false)...)
	}
	kind := func(s string) (rune, int) { // l for a letter, n for a number, s for a space, o for anything else
		r, size := utf8.DecodeRuneInString(s)
		switch {
		case size == 0:
			return 0, 0
		case unicode.IsLetter(r):
			return 'l', size
		case unicode.IsNumber(r):
			return 'n', size
		case unicode.IsSpace(r):
			return 's', size
		}
		return 'o', size
	}
	for len(text) > 0 {
		n := 0
		for _, end := range []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"} {
			if strings.HasPrefix(text, end) {
				n = len(end)
				break
			}
		}
		if n == 0 {
			if text[0] == ' ' {
				n = 1
			}
			if k, size := kind(text[n:]); k != 0 && k != 's' {
				for next := k; next == k; next, size = kind(text[n:]) {
					n += size
				}
			} else { // only spaces. The last one belongs to the next word, if there's one
				n = 0
				last := 0
				for k, size := kind(text); k == 's'; k, size = kind(text[n:]) {
					n, last = n+size, size
				}
				if n > last && n < len(text) {
					n -= last
				}
			}
		}
		words = append(words, text[:n])
		text = text[n:]
	}
	return words
}

// Message is one turn of a chat.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Chat writes a conversation down in the form that the model was trained on, and leaves the answer open.
func (t *Tokenizer) Chat(messages []Message) ([]int, error) {
	start, ok1 := t.ids["<|im_start|>"]
	end, ok2 := t.ids["<|im_end|>"]
	if !ok1 || !ok2 {
		return nil, errors.New("this model wasn't trained to chat")
	}
	if len(messages) == 0 {
		return nil, errors.New("there are no messages")
	}
	if messages[0].Role != "system" {
		messages = append([]Message{{"system", "You are a helpful AI assistant named SmolLM, trained by Hugging Face"}}, messages...)
	}
	var ids []int
	for _, m := range messages {
		if m.Role != "system" && m.Role != "user" && m.Role != "assistant" {
			return nil, fmt.Errorf("the role is %q, but it has to be system, user or assistant", m.Role)
		}
		ids = append(ids, start)
		ids = append(ids, t.Encode(m.Role+"\n"+m.Content)...)
		ids = append(ids, end)
		ids = append(ids, t.Encode("\n")...)
	}
	return append(append(ids, start), t.Encode("assistant\n")...), nil
}
