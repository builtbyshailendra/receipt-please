# Receipt, please

An LLM server that gives you a receipt with every answer: where the time went, who made you wait, and what would have changed that.

**[Try it in your browser](https://builtbyshailendra.github.io/receipt-please/)**. The whole server runs in the tab, with a real model.

[![Three people ask at once. The strips show whose work the server did while each of them waited, and the receipt explains Ben's eight seconds](docs/page.png)](https://builtbyshailendra.github.io/receipt-please/)

Ben asked for the capital of Italy and waited 8 seconds. This is his receipt from the real server:

```
  RECEIPT a5d82b22cda6        30 Dec 2026, 00:05:49

  Reading your text                       0.08 s   37 tokens
  Writing the answer                      0.07 s   8 tokens
  Waiting for others                      8.25 s
    while others had their turn           8.10 s
    sharing each step with others         0.15 s
  The server itself                       0.00 s
  -----------------------------------------------
  Total                                   8.40 s   the first word came after 8.23 s

  What would have changed that
  without ann's 1,645-token text          8.19 s faster   the first word 8.12 s sooner
  fair turns                              5.91 s faster   the first word 7.59 s sooner
  nobody else on the server               8.28 s faster   the first word 8.16 s sooner
```

An ordinary server would show you a slow request. This one says that Ann's report was in front of it, and that a different order would have helped. It was right: with `--order fair`, Ben had his answer after 1.9 seconds.

## Run it

```sh
docker run -p 8080:8080 -e OPERATOR_KEY=choose-one ghcr.io/builtbyshailendra/receipt-please
```

or, with Go 1.27, `GOEXPERIMENT=simd go build` and then `./receipt-please`, which downloads the model once (SmolLM2-135M, 98 MB). There are ready-made programs under [Releases](https://github.com/builtbyshailendra/receipt-please/releases).

It speaks the language of OpenAI's chat API, so existing programs work with it:

```sh
curl localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "What is the capital of Italy?"}], "user": "ben"}'
curl localhost:8080/receipts/a5d82b22cda6     # the address is in the X-Receipt header
```

Each answer also has the receipt as JSON. `http://localhost:8080/#key=choose-one` shows live who has the machine. (Without Docker you don't need the key, because the server lets its own computer see everything.)

## Can you trust the receipt?

The lines of a receipt add up to the real time, because the server writes down each step and who was in it. But "without Ann's text, 8 seconds faster" is a claim about something that didn't happen. So I made it happen.

`receipt-please prove` plays 8 pieces of [real traffic](traffic) (320 requests, recorded in Azure) on the real model. Then it takes out a request that was blamed a lot, plays the piece again, and looks how much faster everybody else really got.

| | The receipts | Blame whoever was being served |
|---|--:|--:|
| Somebody really got the answer at least 2 s sooner (132 cases). Missed, with less than 0.5 s on the receipt | 6 | 76 |
| The same for at least 1 s (247 cases), with less than 0.25 s on the receipt | 33 | 150 |
| Off by, in the middle of all 516 cases | 0.7 s | 1.0 s |

No computer is equally fast all the time. On the shared machine where I did this, the same traffic played twice differs by 1.2 s in the middle, so I played everything three times. The replay without anybody missing repeats the real times with an error of 0.4 s in the middle, of 4.5 s.

My first version did it the obvious way: blame whoever was being served while you waited. That's often wrong. Somebody who was done before you came can be the reason for the queue in front of you. So now the server plays the last minutes again in its head, each time without one of the others. That takes milliseconds, because the scheduler is the same code, only with a formula for the time instead of a model.

## What it does with this

- **Fair turns.** With `--order fair`, whoever got the least so far goes first. Ann's report is still read, but only with what the others leave over.
- **An honest no.** With `--patience 10s`, a request that would wait longer than that gets a 429 at once, with the time after which it's worth coming back. The server knows, because it can play the future too.
- **Settings that you can choose with numbers.** Each receipt says what fair turns, twice the memory or smaller steps would have changed.
- **Names only for the operator.** Everybody else reads "without someone else's 1,645-token text". Texts are only used again for the same user, because otherwise one could find out by the time it takes whether somebody else had asked the same.
- **Metrics for Prometheus**, with the usual ones and with `receipt_delay_seconds_total{user="ann"}`: how long others have waited because of Ann.

## The engine

It's written from scratch in Go and uses no library: reading the model file, cutting text into tokens, the model itself, the scheduler and the server.

- Requests come and go at every step, long texts are read in pieces, and memory is given out in pages of 32 tokens, which requests can share if they begin the same way.
- The same question gets the same answer, bit for bit, however busy the server is and whoever shares the steps.
- **It's as exact as llama.cpp.** At 7,351 places in old books and code, it chose the same next token as exact arithmetic 96.1% of the time. For llama.cpp that number is 96.1% too, with the same model file.
- **It isn't as fast.** On a computer with two processors it writes 120 tokens a second for one person, and llama.cpp 135. It reads about 380 a second, and llama.cpp 880. If you need speed, use llama.cpp or vLLM.

One line made the biggest difference. After a wide vector instruction, this processor runs ordinary arithmetic many times slower, until you tell it that the wide part is over. Go doesn't do that for you yet. With that one instruction in the right places, a softmax went from 23 microseconds to 1.

## Where things are

| | |
|---|---|
| [`internal/engine/planner.go`](internal/engine/planner.go) | Decides what goes into the next step. It knows neither the model nor the clock |
| [`internal/engine/book.go`](internal/engine/book.go) | Splits the time of each step among those who were there |
| [`internal/engine/costs.go`](internal/engine/costs.go) | The formula for the time of a step, which learns while the server runs |
| [`internal/engine/simulate.go`](internal/engine/simulate.go), [`receipt.go`](internal/engine/receipt.go) | Plays traffic again, and writes receipts |
| [`internal/model`](internal/model) | The model, with fast inner loops for PCs, ARM and browsers |
| [`internal/server`](internal/server) | HTTP, metrics, and who may see what |
| [`web`](web) | The same server for the browser |
| [`compare`](compare) | The comparison with exact arithmetic and with llama.cpp |

The tests run the scheduler in virtual time, use a tiny made-up model for the rest, and check the real model on every change: against llama.cpp, with OpenAI's own Python package, on ARM and as WebAssembly.

## What it can't do

It runs one family of models (Llama, with 4-bit weights), on the processor, and is made for small ones. It has one queue for one machine. The replay assumes that the others would have asked at the same moment anyway. In real life, people who get their answers faster also ask the next question sooner.

SmolLM2 is made by Hugging Face and has the Apache 2.0 licence. The [traffic](traffic) comes from Microsoft (CC BY 4.0). The page uses the fonts Archivo and Share Tech Mono (SIL Open Font License). The code here has the MIT licence.
