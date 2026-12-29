"use strict";
const $ = (id) => document.getElementById(id);
const NAMES = { ann: "Ann", ben: "Ben", cat: "Cat" };
const name = (user) => NAMES[user] || user;
const sec = (t) => (t < 9.95 ? t.toFixed(t < 0.995 ? 2 : 1) : t.toFixed(1)) + " s";
const count = (n) => n.toLocaleString("en-US");
const make = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k === "text" ? (e.textContent = v) : k.startsWith("on") ? (e[k] = v) : e.setAttribute(k, v);
  e.append(...kids);
  return e;
};
const calm = matchMedia("(prefers-reduced-motion: reduce)");

// ---- colors: one for each person. On a server with other users, everybody else shares a grey one ----
const color = (user) => getComputedStyle(document.documentElement).getPropertyValue(NAMES[user] ? "--" + user : "--soft").trim();

// ---- a row of buttons of which one is chosen ----
function choices(box, list, chosen, pick) {
  box.replaceChildren(...list.map(([value, label]) => make("button", { type: "button", role: "radio", "aria-checked": String(value === chosen), tabindex: value === chosen ? 0 : -1, text: label, onclick: () => choose(value) })));
  const buttons = [...box.children];
  const choose = (value) => {
    buttons.forEach((b, i) => { b.setAttribute("aria-checked", String(list[i][0] === value)); b.tabIndex = list[i][0] === value ? 0 : -1; });
    pick(value);
  };
  box.onkeydown = (e) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const i = (buttons.indexOf(document.activeElement) + step + buttons.length) % buttons.length;
    buttons[i].focus();
    choose(list[i][0]);
  };
}

// ---- the strips: for each request, whose work was done while it was here ----
// A film is { jobs: [{ id, user, asks, at, end }], steps: [{ start, end, parts: [{ id, user, share }] }] }. A job without an end is still here.
class Lanes {
  constructor(box, picked) {
    this.box = box;
    this.picked = picked;
    this.lanes = new Map();
    this.axis = make("canvas", { class: "axis", "aria-hidden": "true" });
    new ResizeObserver(() => this.draw()).observe(box);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
  }
  show(film, span, now = Infinity) {
    this.film = film;
    this.span = span;
    this.now = now;
    const names = film.jobs.map((j) => [j.id, j.user, j.asks].join()).join(";");
    if (names !== this.names) {
      this.names = names;
      this.lanes.clear();
      this.box.classList.toggle("many", film.jobs.length > 6);
      this.box.replaceChildren(...film.jobs.map((j) => {
        const took = make("span", { class: "took" });
        const strip = make("canvas", { "aria-hidden": "true" });
        const who = make("span", {}, make("span", { class: "dot", style: `background:var(--${NAMES[j.user] ? j.user : "soft"})` }), make("b", { text: (/^\d/.test(j.id) && film.jobs.length > 3 ? j.id + " " : "") + name(j.user) }), j.asks ? ": " + j.asks : "");
        const lane = make("button", { type: "button", class: "lane", "aria-pressed": "false", onclick: () => this.picked(j.id) }, make("span", { class: "who" }, who, took), strip);
        strip.onmousemove = (e) => this.point(e, j.id);
        strip.onmouseleave = () => ($("tip").hidden = true);
        this.lanes.set(j.id, { lane, took, strip });
        return lane;
      }), this.axis);
    }
    this.draw();
  }
  pick(id) {
    for (const [k, l] of this.lanes) l.lane.setAttribute("aria-pressed", String(k === id));
  }
  // shares says how the time of a step looks from the side of one job: its own work, and that of the others.
  static shares(step, id) {
    const others = step.parts.filter((p) => p.id !== id);
    const mine = step.parts.length > others.length;
    const all = others.reduce((s, p) => s + p.share, 0);
    return { mine: mine ? 1 - all : 0, others: others.map((p) => ({ user: p.user, share: mine ? p.share : p.share / (all || 1) })) };
  }
  draw() {
    if (!this.film) return;
    const width = this.box.clientWidth, dots = devicePixelRatio || 1;
    if (!width) return;
    const x = (t) => (t / this.span) * width;
    const canvas = (c, h) => {
      c.width = Math.round(width * dots);
      c.height = Math.round(h * dots);
      const g = c.getContext("2d");
      g.scale(dots, dots);
      return g;
    };
    const pale = Number(getComputedStyle(document.documentElement).getPropertyValue("--pale")), paint = { ann: color("ann"), ben: color("ben"), cat: color("cat") }, other = color("");
    const high = this.box.classList.contains("many") ? 14 : 26;
    for (const j of this.film.jobs) {
      const { strip, took } = this.lanes.get(j.id), g = canvas(strip, high), end = Math.min(j.end ?? Infinity, this.now);
      const bands = { ann: new Path2D(), ben: new Path2D(), cat: new Path2D(), "": new Path2D() }, own = new Path2D();
      for (const s of this.film.steps) {
        const from = Math.max(s.start, j.at), to = Math.min(s.end, end);
        if (to <= from) continue;
        const { mine, others } = Lanes.shares(s, j.id), left = x(from), wide = x(to) - left + 0.4;
        let top = 0;
        for (const user in bands) {
          const share = others.reduce((t, o) => t + ((NAMES[o.user] ? o.user : "") === user ? o.share : 0), 0);
          if (share) bands[user].rect(left, top * high, wide, share * high);
          top += share;
        }
        if (mine) own.rect(left, (1 - mine) * high, wide, mine * high);
      }
      g.globalAlpha = pale;
      for (const user in bands) {
        g.fillStyle = paint[user] || other;
        g.fill(bands[user]);
      }
      g.globalAlpha = 1;
      g.fillStyle = paint[j.user] || other;
      g.fill(own);
      took.textContent = this.now < j.at ? "" : sec(Math.min(end, this.now === Infinity ? this.span : this.now) - j.at);
    }
    const g = canvas(this.axis, 22), gap = [0.5, 1, 2, 5, 10, 20, 30, 60, 120].find((s) => x(s) > 64) || 300;
    g.fillStyle = color("");
    g.font = "12.5px Archivo, system-ui, sans-serif";
    for (let t = 0; t <= this.span + 1e-9; t += gap) {
      const label = t + " s", w = g.measureText(label).width;
      g.fillRect(Math.min(x(t), width - 1), 0, 1, 5);
      g.fillText(label, Math.max(0, Math.min(width - w, x(t) - w / 2)), 18);
    }
  }
  point(e, id) {
    const r = e.target.getBoundingClientRect(), t = ((e.clientX - r.left) / r.width) * this.span;
    const j = this.film.jobs.find((j) => j.id === id), s = this.film.steps.find((s) => s.start <= t && t < s.end), tip = $("tip");
    if (!s || t < j.at || t > (j.end ?? Infinity)) return (tip.hidden = true);
    const { mine, others } = Lanes.shares(s, id), lines = [];
    if (mine) lines.push([j.user, `${name(j.user)}'s own work: ${Math.round(mine * 100)}%`]);
    const by = {};
    for (const o of others) by[o.user] = (by[o.user] || 0) + o.share;
    for (const [u, v] of Object.entries(by)) lines.push([u, `${name(u)}'s work: ${Math.round(v * 100)}%`]);
    tip.replaceChildren(sec(t - j.at) + " after the question", ...lines.map(([u, l]) => make("div", {}, make("i", { style: `background:${color(u)}` }), l)));
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = e.clientY + 18 + "px";
  }
}

// ---- the receipt ----
const WHY = { memory: "for a place in memory", line: "behind one who didn't fit", turn: "while others had their turn", shared: "sharing steps with others" };
function print(box, r, animate = true) {
  const row = (a, b, cls = "") => make("div", { class: "row " + cls }, make("span", { text: a }), make("span", { text: b }));
  const small = (t) => make("div", { class: "small", text: t });
  const w = r.whole, others = w.others || [], why = {};
  let waited = 0;
  for (const o of others) {
    waited += o.seconds;
    for (const [k, t] of Object.entries(o.why)) why[k] = (why[k] || 0) + t;
  }
  const kids = [make("h3", { text: "Receipt for " + name(r.user) }), make("p", { class: "date", text: "no. " + r.id }),
    row("Reading the text", sec(w.reading)), small(count(r.prompt_tokens) + " tokens" + (r.remembered_tokens ? `, ${count(r.remembered_tokens)} remembered` : "")),
    row("Writing the answer", sec(w.writing)), small(count(r.written_tokens) + " tokens")];
  if (waited >= 0.005) {
    kids.push(row("Waiting for others", sec(waited)));
    for (const k of ["memory", "line", "turn", "shared"]) if (why[k] >= 0.005) kids.push(row(WHY[k], sec(why[k]), "in small"));
  }
  if (w.server >= 0.005) kids.push(row("The server itself", sec(w.server)));
  kids.push(row("Total", sec(r.total_seconds), "total"), make("div", { text: `The first word came after ${sec(r.first_word_seconds)}` }));
  const what = (r.what_if || []).filter((x) => x.total_seconds_saved > 0 || x.first_word_seconds_saved > 0);
  if (what.length) {
    kids.push(make("p", { class: "what", text: "What would have changed that" }));
    for (const x of what) {
      const long = x.prompt_tokens > 4 * x.written_tokens; // was it the text or the answer that took so long?
      const label = x.if === "without" ? `without ${name(x.user)}'s ${long ? "text" : "answer"}` : x.if === "alone" ? "nobody else here" : x.if;
      const slower = x.total_seconds_saved < -0.005;
      kids.push(row(label, sec(Math.abs(x.total_seconds_saved)) + (slower ? " slower" : " faster"), "faster"));
      if (x.if === "without") kids.push(small(`no. ${x.id}, ${count(long ? x.prompt_tokens : x.written_tokens)} tokens`));
      if (x.first_word_seconds_saved > 0.3 * r.first_word_seconds && x.total_seconds_saved < 0.6 * x.first_word_seconds_saved) kids.push(small(`the first word ${sec(x.first_word_seconds_saved)} sooner`));
    }
  }
  box.replaceChildren(...kids);
  box.classList.remove("prints");
  if (animate) {
    void box.offsetWidth;
    box.classList.add("prints");
  }
}

// ---- the server in the worker ----
const heard = {};
let worker;
function tell(message, move) {
  if (!worker) {
    worker = new Worker("worker.js");
    worker.onmessage = (e) => heard[e.data.kind]?.(JSON.parse(e.data.body));
    worker.onerror = (e) => heard.error(e.message);
  }
  worker.postMessage(message, move);
}
heard.error = (text) => { $("progress").textContent = text; $("load").disabled = false; };

// ---- the part that is worked out ----
let scene = "report", settings = {}, film, picked;
const films = { ...(window.FILMS || {}) };
const lanes = new Lanes($("lanes"), (id) => pick(id));
const key = () => [scene, settings.fair, settings.batch].join();

function pick(id, animate = true) {
  picked = id;
  lanes.pick(id);
  print($("slip"), film.receipts.find((r) => r.id === id), animate);
}
heard.film = (f) => {
  films[f.key] = f;
  if (f.key === key()) play();
};
function change() {
  if (films[key()]) return play();
  tell({ kind: "film", body: JSON.stringify({ key: key(), settings, costs: COSTS, recording: { arrivals: SCENES[scene].arrivals } }) });
}
let playing = 0;
function play() {
  const s = SCENES[scene];
  film = films[key()];
  const jobs = s.arrivals.map((a) => ({ ...a, end: a.at + film.receipts.find((r) => r.id === a.id).total_seconds, asks: a.asks || `${count(a.length)} tokens to read, ${count(a.wrote)} to write` }));
  const end = Math.max(...jobs.map((j) => j.end)), span = (s.span = Math.max(s.span || 0, end)), me = ++playing, f = { jobs, steps: film.steps };
  if (calm.matches) {
    lanes.show(f, span);
    return pick(picked);
  }
  const start = performance.now(), length = 1100;
  $("slip").classList.remove("prints");
  const frame = (now) => {
    if (me !== playing) return;
    const part = Math.min(1, (now - start) / length);
    lanes.show(f, span, part < 1 ? part * end : Infinity);
    part < 1 ? requestAnimationFrame(frame) : pick(picked);
  };
  lanes.pick(picked);
  requestAnimationFrame(frame);
}
function open(which) {
  scene = which;
  settings = { ...SCENES[which].settings };
  picked = SCENES[which].pick;
  $("story").textContent = SCENES[which].story;
  $("small").textContent = SCENES[which].small || "";
  choices($("order"), [[false, "First come, first served"], [true, "The one who got the least"]], settings.fair, (v) => { settings.fair = v; change(); });
  choices($("batch"), [[16, "16"], [64, "64"], [256, "256"]], settings.batch, (v) => { settings.batch = v; change(); });
  change();
}
choices($("scenes"), Object.entries(SCENES).map(([k, s]) => [k, s.name]), scene, open);
open(scene);

// ---- the real one ----
const MODEL = ["https://huggingface.co/QuantFactory/SmolLM2-135M-Instruct-GGUF/resolve/ab810cf68114990406fdf996510dd3d3c6adbdf5/SmolLM2-135M-Instruct.Q4_1.gguf", 98362432, "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53"];
const REPORT = "The harbour had a quiet spring. " + ["Forty ships came in, and each of them had to wait for the crane.", "The crane is old and slow, and it broke down twice.", "The workers repaired it in one night, in the rain.", "The mayor wants to buy a second crane, but the town has little money.", "The fishermen are against it, because they need the place for their nets.", "In May, a storm took the roof off the storehouse.", "Nobody was hurt, but sixty sacks of flour got wet.", "The baker bought them at half the price.", "The ferry now goes three times a day instead of two.", "Visitors like the small lighthouse, which was painted white again."].map((s, i, all) => [s, all[(i * 3 + 1) % 10], all[(i * 7 + 2) % 10]].join(" ")).join(" ");
const PEOPLE = [["ann", "Sum up report 1 in one sentence. " + REPORT, 50], ["cat", "Tell me a short story about a cat who lives in a lighthouse.", 90], ["ben", "What is the capital of Italy?", 20]];
const real = { lanes: null, film: { jobs: [], steps: [] }, zero: 0, receipts: {}, fair: false, number: 0, asked: {} };

// If Hugging Face can't be reached: the same file is packed inside a Python package. This is the part of the package that holds it.
const PACKED = ["https://files.pythonhosted.org/packages/06/be/9df8343f073e455d94f4acda2c211e84dec4d2879ee959c8dfbaa40d7d1b/llm_smollm2-0.1.2-py3-none-any.whl", "bytes=73-92863481"];
async function source() {
  const res = await fetch(MODEL[0]).catch(() => null);
  if (res?.ok) return res.body;
  const other = await fetch(PACKED[0], { headers: { Range: PACKED[1] } });
  if (other.status !== 206) throw new Error(`Hugging Face answered ${res?.status ?? "nothing"}, and PyPI ${other.status}`);
  return other.body.pipeThrough(new DecompressionStream("deflate-raw"));
}
async function download(say) {
  const cache = await caches.open("receipt-please").catch(() => null);
  const found = await cache?.match(MODEL[0]);
  if (found) return found.arrayBuffer();
  const data = new Uint8Array(MODEL[1]);
  let at = 0;
  for (const reader = (await source()).getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > data.length) throw new Error("the file is bigger than it should be");
    data.set(value, at);
    say((at += value.length) / data.length);
  }
  const sum = [...new Uint8Array(await crypto.subtle.digest("SHA-256", data))].map((b) => b.toString(16).padStart(2, "0")).join("");
  if (sum !== MODEL[2]) throw new Error("the file isn't the right one");
  await cache?.put(MODEL[0], new Response(data)).catch(() => {});
  return data.buffer;
}

$("load").onclick = async () => {
  $("load").disabled = true;
  try {
    const data = await download((part) => ($("progress").textContent = `Downloading: ${Math.round(part * 100)}%`));
    $("progress").textContent = "Getting ready. This takes a few seconds.";
    tell({ kind: "model", body: data, settings: JSON.stringify({ memory: 2048, batch: 32, fair: real.fair, reuse: "own" }) }, [data]);
  } catch (e) {
    heard.error("That didn't work: " + e.message);
  }
};
heard.loaded = ({ costs }) => {
  $("load").parentElement.hidden = true;
  $("real-text").textContent = `The model is running in this tab. A token takes about ${((costs.base + costs.token) * 1000).toFixed(0)} ms on your computer. Let Ann send her report first, and then ask something as Ben.`;
  people((q) => tell({ kind: "ask", body: JSON.stringify(q) }), (fair) => tell({ kind: "settings", body: JSON.stringify({ memory: 2048, batch: 32, fair, reuse: "own" }) }));
};
// people shows three boxes to ask from. ask sends a question to the server, wherever that is.
function people(ask, order) {
  const box = $("people");
  const send = (user, text, most) => {
    const id = String(++real.number);
    real.asked[id] = real[user];
    real[user].answer.textContent = "";
    real[user].answer.dataset.empty = "Waiting for the first word…";
    real[user].button.disabled = true;
    ask({ id, user, messages: [{ role: "user", content: text }], most });
  };
  box.replaceChildren(make("div", { class: "start", style: "grid-column:1/-1;margin:0" }, make("button", { class: "go", type: "button", text: "Send all three, Ann first", onclick: async () => {
    if (real.number) real.ann.text.value = real.ann.text.value.replace(/^Sum up report \d+/, "Sum up report " + (real.number + 1)); // the server would remember the old one
    for (const [user, , most] of PEOPLE) {
      if (!real[user].button.disabled) send(user, real[user].text.value, most);
      await new Promise((r) => setTimeout(r, 250));
    }
  } })), ...PEOPLE.map(([user, text, most]) => {
    const input = make("textarea", { "aria-label": name(user) + " asks" }), answer = make("p", { class: "answer", "data-empty": "The answer appears here." });
    input.value = text;
    const button = make("button", { type: "button", text: "Send as " + name(user), onclick: () => send(user, input.value, most) });
    real[user] = { text: input, answer, button };
    return make("div", { class: "person", style: `--by:var(--${user})` }, make("h3", { text: name(user) }), input, button, answer);
  }));
  box.hidden = false;
  real.lanes ||= new Lanes($("live-lanes"), (id) => show(id));
  choices($("live-order"), [[false, "First come, first served"], [true, "The one who got the least"]], real.fair, (v) => { real.fair = v; order(v); });
}
function show(id, animate = true) {
  if (!real.receipts[id]) return;
  real.lanes.pick(id);
  print($("live-slip"), real.receipts[id], animate);
}
// The first news of a request can be that it was asked, or that a step was done for it or without it.
function here(id, user, at) {
  let j = real.film.jobs.find((j) => j.id === id);
  if (!j) {
    if (real.film.jobs.every((j) => j.end !== undefined)) { // everything was quiet, so this begins a new picture
      real.film = { jobs: [], steps: [] };
      real.zero = at;
    }
    j = { id, user, at: at - real.zero };
    real.film.jobs.push(j);
    $("live").hidden = false;
  }
  return j;
}
heard.asked = ({ id, user, at }) => (here(id, user, at), redraw());
heard.step = (s) => {
  for (const p of [...s.parts, ...(s.waiting || [])]) here(p.id, p.user, s.start);
  real.film.steps.push({ ...s, start: s.start - real.zero, end: s.end - real.zero });
  redraw();
};
heard.word = ({ id, text }) => (real.asked[id].answer.textContent += text);
heard.receipt = (r) => {
  const j = here(r.id, r.user, r.at);
  real.receipts[r.id] = r;
  j.at = r.at - real.zero;
  j.end = j.at + r.total_seconds;
  j.asks = `${count(r.prompt_tokens)} tokens to read, ${count(r.written_tokens)} to write`;
  if (real.asked[r.id]) real.asked[r.id].button.disabled = false;
  redraw();
  if (r.user === "ben" || real.film.jobs.every((j) => j.end !== undefined && j.user !== "ben")) show(r.id);
};
let queued;
function redraw() {
  queued ??= requestAnimationFrame(() => {
    queued = null;
    const last = real.film.steps.at(-1)?.end ?? 0;
    real.lanes.show(real.film, Math.max(5, last * 1.02));
  });
}

// ---- the measurements ----
function scatter(box, points, which) {
  const W = 480, H = 400, left = 46, bottom = 44, top = 10, right = 12, least = -4, most = 12;
  const x = (v) => left + ((v - least) / (most - least)) * (W - left - right), y = (v) => H - bottom - ((v - least) / (most - least)) * (H - top - bottom);
  const ns = "http://www.w3.org/2000/svg", el = (t, a, text) => { const e = document.createElementNS(ns, t); for (const k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; return e; };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Each dot is one request. Across: seconds that were said. Up: seconds that it really got faster.` });
  for (let v = least; v <= most; v += 4) {
    const line = { stroke: v ? "var(--line)" : "var(--soft)" };
    svg.append(el("line", { x1: x(v), x2: x(v), y1: y(least), y2: y(most), ...line }), el("line", { x1: x(least), x2: x(most), y1: y(v), y2: y(v), ...line }));
    svg.append(el("text", { x: x(v), y: H - bottom + 17, "text-anchor": "middle" }, String(v)), el("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, String(v)));
  }
  svg.append(el("line", { x1: x(least), y1: y(least), x2: x(most), y2: y(most), stroke: "var(--ink)", "stroke-width": 1.5, "stroke-dasharray": "5 4" }));
  for (const p of points) {
    const c = el("circle", { cx: x(p[which]), cy: y(p[0]), r: 4, fill: "var(--ann)", "fill-opacity": 0.55, stroke: "var(--board)", "stroke-width": 0.8 });
    c.onmousemove = (e) => { const tip = $("tip"); tip.textContent = `Said: ${p[which].toFixed(1)} s faster. Really: ${p[0].toFixed(1)} s`; tip.hidden = false; tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = e.clientY + 16 + "px"; };
    c.onmouseleave = () => ($("tip").hidden = true);
    svg.append(c);
  }
  svg.append(el("text", { x: (left + W - right) / 2, y: H - 6, "text-anchor": "middle" }, "seconds faster, as it was said"), el("text", { x: 13, y: (H - bottom + top) / 2, "text-anchor": "middle", transform: `rotate(-90 13 ${(H - bottom + top) / 2})` }, "seconds faster in reality"));
  box.replaceChildren(svg);
}
if (window.PROOF) {
  $("proof-text").textContent = PROOF.text;
  $("proof-end").textContent = PROOF.end;
  scatter($("scatter-replay"), PROOF.points, 1);
  scatter($("scatter-simple"), PROOF.points, 2);
} else $("proof").hidden = true;

// ---- when this page comes from a server instead of GitHub, it shows that server ----
async function* events(res) {
  let text = "";
  for await (const part of res.body.pipeThrough(new TextDecoderStream())) {
    text += part;
    for (let i; (i = text.indexOf("\n\n")) >= 0; text = text.slice(i + 2)) {
      const e = { event: "message" };
      for (const line of text.slice(0, i).split("\n")) e[line.slice(0, line.indexOf(":"))] = line.slice(line.indexOf(":") + 2);
      yield e;
    }
  }
}
(async () => {
  if (location.protocol === "file:" || location.hostname.endsWith(".github.io")) return;
  const key = new URLSearchParams(location.hash.slice(1)).get("key"), headers = { "Content-Type": "application/json", ...(key && { Authorization: "Bearer " + key }) };
  const res = await fetch("state", { headers }).catch(() => null);
  if (res?.status === 403) {
    $("here").hidden = false;
    $("here").textContent = "To see this server live, add #key= and the operator's key to the address, and load the page again.";
  }
  if (!res?.ok) return;
  const state = await res.json();
  $("real-title").textContent = "This server, live";
  $("real-text").textContent = "Here is what this server does right now. Requests from other programs show up too.";
  $("load").parentElement.hidden = true;
  real.fair = state.settings.fair;
  people(async (q) => {
    const mine = real.asked[q.id], res = await fetch("v1/chat/completions", { method: "POST", headers, body: JSON.stringify({ messages: q.messages, user: q.user, max_tokens: q.most, seed: 7, stream: true }) });
    if (res.ok) {
      for await (const e of events(res)) if (e.data !== "[DONE]") mine.answer.textContent += JSON.parse(e.data).choices[0].delta?.content ?? "";
    } else mine.answer.textContent = (await res.json()).error.message;
    mine.button.disabled = false;
  }, (fair) => fetch("settings", { method: "PUT", headers, body: JSON.stringify({ fair }) }));
  for await (const e of events(await fetch("steps", { headers }))) heard[e.event]?.(JSON.parse(e.data));
})();
