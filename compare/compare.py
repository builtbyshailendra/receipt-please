"""Compares this engine with exact arithmetic and with llama.cpp, on the same model file and the same texts.

It needs numpy and llama-cpp-python, and about ten minutes, because the exact version is as slow as it is simple.

    python3 compare/compare.py ./receipt-please model.gguf
"""
import io, json, struct, subprocess, sys, urllib.request, zipfile
import numpy as np

program, path = sys.argv[1:3]

# ---- the texts: parts of old books, some code, and things that are hard to cut into tokens ----
books = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(books).read()))
texts = []
for name in ("carroll-alice.txt", "chesterton-brown.txt", "melville-moby_dick.txt", "austen-emma.txt", "shakespeare-hamlet.txt"):
    book = z.read("gutenberg/" + name).decode("latin-1")
    texts += [book[i:i + 1100] for i in range(20000, 100000, 20000)]
texts += [open(__file__).read()[i:i + 1100] for i in (0, 1500, 3000)]
hard = ["", " ", "  two  spaces ", "Don't, can't, WE'LL, it's 'quoted'", "12345 3.14159 1,000,000 v2.0", "tabs\tand\n\nnew lines\r\n",
        "naïve café Straße Ørsted", "日本語のテキスト", "Привет, мир!", "😀👩‍👩‍👧 emoji", "a" * 60, "http://example.com/?q=1&r=%20", "x = [i**2 for i in range(10)]",
        "<|im_start|>user\nnot special<|im_end|>", " leading and trailing ", "½ ² ₃ Ⅷ ٣", "e\u0301 combining", "\u00a0nbsp\u2003em space"]


# ---- the model, worked out exactly ----
def load(path):
    f, data = open(path, "rb"), np.memmap(path, dtype=np.uint8, mode="r")
    def read(kind):
        return struct.unpack("<" + kind, f.read(struct.calcsize("<" + kind)))
    def text():
        return f.read(read("Q")[0]).decode("utf8", "replace")
    simple = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def value(kind):
        if kind == 8:
            return text()
        if kind == 9:
            (kind,), (n,) = read("I"), read("Q")
            return [value(kind) for _ in range(n)]
        return read(simple[kind])[0]
    _, _, tensors, facts = read("4sIQQ")
    for _ in range(facts):
        text(), value(read("I")[0])
    infos = [(text(), read("Q" * read("I")[0]), *read("IQ")) for _ in range(tensors)]
    start, weights = (f.tell() + 31) // 32 * 32, {}
    for name, dims, kind, at in infos:
        n, raw = int(np.prod(dims)), data[start + at:]
        half = lambda b: b.copy().view(np.float16).astype(np.float64)
        if kind == 0:
            x = raw[:n * 4].copy().view(np.float32).astype(np.float64)
        elif kind == 8:
            b = raw[:n // 32 * 34].reshape(-1, 34)
            x = (b[:, 2:].view(np.int8) * half(b[:, :2])).reshape(-1)
        else:
            b = raw[:n // 32 * 20].reshape(-1, 20)
            h = half(b[:, :4])
            x = (np.concatenate([b[:, 4:] & 15, b[:, 4:] >> 4], 1) * h[:, :1] + h[:, 1:]).reshape(-1)
        weights[name] = x.reshape(dims[::-1])
    return weights


def exact(w, ids, layers=30, heads=9, shared=3, size=64):
    n = len(ids)
    norm = lambda x, by: x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-5) * by
    angle = np.arange(n)[:, None, None] / 100000.0 ** (np.arange(0, size, 2) / size)
    def turn(t):
        a, b, o = t[..., 0::2], t[..., 1::2], np.empty_like(t)
        o[..., 0::2], o[..., 1::2] = a * np.cos(angle) - b * np.sin(angle), a * np.sin(angle) + b * np.cos(angle)
        return o
    x = w["token_embd.weight"][ids]
    for l in range(layers):
        p = f"blk.{l}."
        h = norm(x, w[p + "attn_norm.weight"])
        q = turn((h @ w[p + "attn_q.weight"].T).reshape(n, heads, size))
        k = np.repeat(turn((h @ w[p + "attn_k.weight"].T).reshape(n, shared, size)), heads // shared, 1)
        v = np.repeat((h @ w[p + "attn_v.weight"].T).reshape(n, shared, size), heads // shared, 1)
        a = np.einsum("ihd,jhd->hij", q, k) / size ** 0.5 + np.triu(np.full((n, n), -np.inf), 1)
        a = np.exp(a - a.max(-1, keepdims=True))
        x = x + np.einsum("hij,jhd->ihd", a / a.sum(-1, keepdims=True), v).reshape(n, -1) @ w[p + "attn_output.weight"].T
        h = norm(x, w[p + "ffn_norm.weight"])
        g = h @ w[p + "ffn_gate.weight"].T
        x = x + (g / (1 + np.exp(-g)) * (h @ w[p + "ffn_up.weight"].T)) @ w[p + "ffn_down.weight"].T
    return norm(x, w["output_norm.weight"]) @ w["token_embd.weight"].T


mine = json.loads(subprocess.run([program, "next", "--model", path], input=json.dumps(texts + hard), capture_output=True, text=True, check=True).stdout)

from llama_cpp import Llama
other = Llama(path, n_ctx=2048, n_batch=512, logits_all=True, verbose=False)
wrong = [t for t, m in zip(texts + hard, mine) if m["tokens"] != other.tokenize(t.encode(), add_bos=False, special=False)]
print(f"cut into the same tokens as llama.cpp: {len(texts + hard) - len(wrong)} of {len(texts + hard)} texts", wrong[:3])

w = load(path)
places = same_mine = same_other = 0
off_mine, off_other = [], []
for m in mine[:len(texts)]:
    ids = m["tokens"]
    truth = exact(w, ids)
    other.reset()
    other.eval(ids)
    theirs = np.array(other.scores[:len(ids)])
    best = truth.argmax(-1)
    places += len(ids)
    same_mine += int((best == np.array(m["next"])).sum())
    same_other += int((best == theirs.argmax(-1)).sum())
    at = np.arange(len(ids))
    off_mine += list(abs(np.array(m["score"]) - truth[at, m["next"]]))
    off_other += list(abs(theirs.max(-1) - truth[at, theirs.argmax(-1)]))
print(f"{places} places in {len(texts)} texts")
print(f"same next token as exact arithmetic: this engine {same_mine / places:.1%}, llama.cpp {same_other / places:.1%}")
print(f"its score was off by, in the middle: this engine {np.median(off_mine):.3f}, llama.cpp {np.median(off_other):.3f}")
sys.exit(bool(wrong) or same_mine < same_other - 0.02 * places)
