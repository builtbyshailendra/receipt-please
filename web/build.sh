#!/bin/sh
# Builds the server for the browser, and works out the first situation of the page in advance, so that it's there at once.
set -e
cd "$(dirname "$0")/.."
GOOS=js GOARCH=wasm GOEXPERIMENT=simd go build -trimpath -ldflags "-s -w" -o /tmp/server.wasm ./web
gzip -9 -n -c /tmp/server.wasm > docs/server.wasm.gz
cp "$(go env GOROOT)/lib/wasm/wasm_exec.js" docs/wasm_exec.js
node web/films.js /tmp/server.wasm > docs/films.js
ls -l docs
