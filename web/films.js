// Runs the server in Node and asks it for the first situation of the page, with both orders.
const fs = require("fs"), path = require("path");
globalThis.require = require;
globalThis.performance ??= require("perf_hooks").performance;
globalThis.crypto ??= require("crypto").webcrypto;
require(path.join(__dirname, "../docs/wasm_exec.js"));
const { SCENES, COSTS } = require("../docs/scenes.js");
const films = {}, want = [false, true];
const slim = (k, v) => (typeof v === "number" ? Math.round(v * 1e5) / 1e5 : v);
globalThis.postMessage = ({ kind, body }) => {
  const b = JSON.parse(body);
  if (kind === "error") throw new Error(b);
  if (kind === "film") films[b.key] = b;
  if (want.length === 0) {
    console.log("// Made by web/build.sh. The first situation of the page, worked out in advance.");
    console.log("window.FILMS = " + JSON.stringify(films, slim) + ";");
    process.exit(0);
  }
  const settings = { ...SCENES.report.settings, fair: want.shift() };
  const key = ["report", settings.fair, settings.batch].join();
  setTimeout(() => globalThis.onmessage({ data: { kind: "film", body: JSON.stringify({ key, settings, costs: COSTS, recording: { arrivals: SCENES.report.arrivals } }) } }));
};
const go = new Go();
WebAssembly.instantiate(fs.readFileSync(process.argv[2]), go.importObject).then(({ instance }) => go.run(instance));
