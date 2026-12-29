//go:build js

// This is the same server, built for a browser. It runs in a worker next to the page, and talks to it with messages instead of HTTP.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"syscall/js"
	"time"
	"unicode/utf8"

	"github.com/builtbyshailendra/receipt-please/internal/engine"
	"github.com/builtbyshailendra/receipt-please/internal/gguf"
	"github.com/builtbyshailendra/receipt-please/internal/model"
	"github.com/builtbyshailendra/receipt-please/internal/tokenizer"
)

var (
	live  *engine.Engine
	words *tokenizer.Tokenizer
	since time.Time
)

func post(kind string, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	js.Global().Call("postMessage", map[string]any{"kind": kind, "body": string(b)})
}

func main() {
	js.Global().Set("onmessage", js.FuncOf(func(_ js.Value, args []js.Value) any {
		m := args[0].Get("data")
		kind, body := m.Get("kind").String(), m.Get("body")
		switch kind {
		case "film": // a simulation
			var q struct {
				Key       string           `json:"key"`
				Settings  engine.Settings  `json:"settings"`
				Costs     engine.Costs     `json:"costs"`
				Recording engine.Recording `json:"recording"`
			}
			if err := json.Unmarshal([]byte(body.String()), &q); err != nil {
				post("error", err.Error())
				return nil
			}
			steps, receipts := engine.Film(q.Settings, q.Costs, 8192, q.Recording)
			post("film", map[string]any{"key": q.Key, "steps": steps, "receipts": receipts})
		case "model": // the model file
			data := make([]byte, body.Get("byteLength").Int())
			js.CopyBytesToGo(data, js.Global().Get("Uint8Array").New(body))
			var set engine.Settings
			if err := json.Unmarshal([]byte(m.Get("settings").String()), &set); err != nil {
				post("error", err.Error())
				return nil
			}
			go load(data, set)
		case "ask":
			var q struct {
				ID       string              `json:"id"`
				User     string              `json:"user"`
				Messages []tokenizer.Message `json:"messages"`
				Most     int                 `json:"most"`
			}
			if err := json.Unmarshal([]byte(body.String()), &q); err != nil {
				post("error", err.Error())
				return nil
			}
			go ask(q.ID, q.User, q.Messages, q.Most)
		case "settings":
			var set engine.Settings
			if json.Unmarshal([]byte(body.String()), &set) == nil && live != nil {
				live.Change(set)
			}
		}
		return nil
	}))
	post("ready", model.Fast)
	select {}
}

func load(data []byte, set engine.Settings) {
	f, err := gguf.Read(data)
	if err == nil {
		words, err = tokenizer.New(f)
	}
	var m *model.Model
	if err == nil {
		m, err = model.New(f, 1)
	}
	if err != nil {
		post("error", err.Error())
		return
	}
	e := engine.New(m, m.Longest, words.End, set)
	e.Warm()
	since = e.Time(0)
	e.Watch = func(s engine.Step) { post("step", s) }
	e.Breath = func() { time.Sleep(time.Millisecond) } // lets messages in
	live = e
	go e.Run(context.Background())
	post("loaded", map[string]any{"costs": e.Look().Costs, "words": words.Len()})
}

func ask(id, user string, messages []tokenizer.Message, most int) {
	prompt, err := words.Chat(messages)
	if err != nil {
		post("error", err.Error())
		return
	}
	post("asked", map[string]any{"id": id, "user": user, "at": time.Since(since).Seconds()})
	var held []byte
	say := func(token int) bool {
		held = append(held, words.Bytes(token)...)
		if utf8.Valid(held) || len(held) > 4 {
			post("word", map[string]any{"id": id, "text": string(held)})
			held = nil
		}
		return true
	}
	receipt, err := live.Do(context.Background(), engine.Request{ID: id, User: user, Owner: user, Prompt: prompt, Most: most, Temperature: 0.2, TopP: 0.9, Seed: 7, Say: say})
	if err != nil {
		post("error", fmt.Sprintf("%s: %v", id, err))
		return
	}
	c := *receipt
	c.What = live.WhatIf(id)
	post("receipt", c)
}
