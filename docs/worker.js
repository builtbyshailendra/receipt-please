// Runs the server (server.wasm.gz) next to the page. While it starts, messages wait.
importScripts("wasm_exec.js");
let waiting = [];
onmessage = (e) => waiting.push(e);
(async () => {
  const res = await fetch("server.wasm.gz");
  if (!res.ok) throw new Error("server.wasm.gz: " + res.status);
  const stream = res.body.pipeThrough(new DecompressionStream("gzip"));
  const go = new Go();
  const { instance } = await WebAssembly.instantiateStreaming(new Response(stream, { headers: { "Content-Type": "application/wasm" } }), go.importObject);
  go.run(instance); // sets onmessage
  const early = waiting;
  waiting = null;
  for (const e of early) onmessage(e);
})().catch((e) => postMessage({ kind: "error", body: JSON.stringify("The server couldn't start here: " + e.message) }));
