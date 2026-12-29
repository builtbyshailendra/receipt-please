package main

import (
	"encoding/json"
	"io"

	"github.com/builtbyshailendra/receipt-please/internal/model"
	"github.com/builtbyshailendra/receipt-please/internal/tokenizer"
)

// next reads a list of texts, and writes for each one its tokens, the likeliest next token after each of them, and its score. That's how
// the tests compare this program with others.
func next(m *model.Model, words *tokenizer.Tokenizer, in io.Reader, out io.Writer) error {
	var texts []string
	if err := json.NewDecoder(in).Decode(&texts); err != nil {
		return err
	}
	type answer struct {
		Tokens []int     `json:"tokens"`
		Next   []int     `json:"next"`
		Score  []float32 `json:"score"`
	}
	var pages []*model.Page
	var list []answer
	for _, text := range texts {
		a := answer{Tokens: append([]int{}, words.Encode(text)...)}
		for len(pages)*model.PageLength < len(a.Tokens) {
			pages = append(pages, m.NewPage())
		}
		for from := 0; from < len(a.Tokens); from += 48 {
			var rows []model.Row
			for i, t := range a.Tokens[from:min(from+48, len(a.Tokens))] {
				rows = append(rows, model.Row{Token: t, At: from + i, Pages: pages, Want: true})
			}
			for _, scores := range m.Step(rows) {
				best := 0
				for i, s := range scores {
					if s > scores[best] {
						best = i
					}
				}
				a.Next, a.Score = append(a.Next, best), append(a.Score, scores[best])
			}
		}
		list = append(list, a)
	}
	return json.NewEncoder(out).Encode(list)
}
