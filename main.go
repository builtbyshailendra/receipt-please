// Receipt, please: a server for a small language model that gives you a receipt with every answer. It says where the time went, who made
// you wait, and what would have changed that.
package main

import (
	"context"
	"embed"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/builtbyshailendra/receipt-please/internal/engine"
	"github.com/builtbyshailendra/receipt-please/internal/fetch"
	"github.com/builtbyshailendra/receipt-please/internal/gguf"
	"github.com/builtbyshailendra/receipt-please/internal/model"
	"github.com/builtbyshailendra/receipt-please/internal/server"
	"github.com/builtbyshailendra/receipt-please/internal/tokenizer"
)

var version = "dev"

//go:embed docs
var docs embed.FS

const help = `Receipt, please: a small LLM server that tells you why you had to wait.

  receipt-please [serve] [flags]     start the server
  receipt-please fetch               only download the model
  receipt-please next < texts.json   for each position in each text, the likeliest next token (to compare with others)
  receipt-please prove < traffic.csv play real traffic again without some of the requests, and check what the receipts said
  receipt-please version

`

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "receipt-please:", err)
		os.Exit(1)
	}
}

func say(format string, a ...any) { fmt.Fprintf(os.Stderr, format+"\n", a...) }

func run(args []string) error {
	command := "serve"
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		command, args = args[0], args[1:]
	}
	f := flag.NewFlagSet("receipt-please", flag.ContinueOnError)
	f.Usage = func() { fmt.Fprint(f.Output(), help, "Flags:\n"); f.PrintDefaults() }
	home, _ := os.UserCacheDir()
	folder := f.String("folder", filepath.Join(home, "receipt-please"), "where the model is kept")
	file := f.String("model", "", "another model file (GGUF, Llama family, Q4_1 with Q8_0 words)")
	processors := f.Int("processors", runtime.GOMAXPROCS(0), "how many to use for the model")
	listen := f.String("listen", "127.0.0.1:8080", "the address to listen on")
	key := f.String("operator-key", os.Getenv("OPERATOR_KEY"), "who sends this key can see everybody's receipts. Without one, only this computer can. Also OPERATOR_KEY")
	patience := f.Duration("patience", 0, "refuse a request at once if its first word would take longer than this, such as 10s. 0 means never")
	order := f.String("order", "first", "first: first come, first served. fair: the user who got the least goes first")
	set := engine.Settings{}
	f.IntVar(&set.Memory, "memory", 4096, "tokens that fit into memory, for all requests together. Each needs 46 kB")
	f.IntVar(&set.Batch, "batch", 64, "tokens that are worked on together, at most. Fewer make writing smoother, more make reading faster")
	f.StringVar(&set.Reuse, "reuse", "own", "who may use again what was read before: own (the same user), all, or off")
	if err := f.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if f.NArg() > 0 {
		return fmt.Errorf("%q isn't expected here. Try --help", f.Arg(0))
	}
	if set.Fair = *order == "fair"; *order != "fair" && *order != "first" {
		return errors.New("--order has to be first or fair")
	}
	if set.Reuse != "own" && set.Reuse != "all" && set.Reuse != "off" {
		return errors.New("--reuse has to be own, all or off")
	}
	if set.Memory < 64 || set.Batch < 1 || *processors < 1 {
		return errors.New("--memory has to be at least 64, and --batch and --processors at least 1")
	}
	if command == "version" {
		fmt.Println("receipt-please", version)
		return nil
	}
	if command != "serve" && command != "fetch" && command != "next" && command != "prove" {
		return fmt.Errorf("there is no command %q. Try --help", command)
	}

	var data []byte
	var err error
	name := fetch.Name
	if *file != "" {
		name = strings.TrimSuffix(filepath.Base(*file), ".gguf")
		data, err = os.ReadFile(*file)
	} else {
		data, err = fetch.Model(*folder, say)
	}
	if err != nil || command == "fetch" {
		return err
	}
	book, err := gguf.Read(data)
	if err != nil {
		return err
	}
	words, err := tokenizer.New(book)
	if err != nil {
		return err
	}
	brain, err := model.New(book, *processors)
	if err != nil {
		return err
	}
	if !model.Fast {
		say("Note: this program runs without vector instructions, so it's about ten times slower than it could be. Build it with GOEXPERIMENT=simd.")
	}
	if command == "next" {
		return next(brain, words, os.Stdin, os.Stdout)
	}

	e := engine.New(brain, brain.Longest, words.End, set)
	e.Warm()
	if command == "prove" {
		go e.Run(context.Background())
		return prove(e, words.Len(), brain.Longest, os.Stdin, os.Stdout)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go e.Run(context.Background())
	page, err := fs.Sub(docs, "docs")
	if err != nil {
		return err
	}
	s := &server.Server{Page: http.FileServerFS(page), Engine: e, Words: words, Name: name, Longest: min(brain.Longest, set.Memory), Patience: *patience, Key: *key}
	h := &http.Server{Handler: s.Handler(), ReadHeaderTimeout: 10 * time.Second}
	l, err := net.Listen("tcp", *listen)
	if err != nil {
		return err
	}
	c := e.Look().Costs
	say("%s is ready on http://%s", name, l.Addr())
	say("A step takes %.1f ms, and each token in it %.2f ms more.", c.Base*1000, c.Token*1000)
	failed := make(chan error, 1)
	go func() { failed <- h.Serve(l) }()
	select {
	case err := <-failed:
		return err
	case <-ctx.Done():
	}
	say("Finishing what was started. Press Ctrl+C again to stop at once.")
	stop()
	wait, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := h.Shutdown(wait); err != nil {
		return h.Close()
	}
	return nil
}
