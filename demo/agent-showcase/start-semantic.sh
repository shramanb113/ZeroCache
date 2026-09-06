#!/usr/bin/env bash
# Launch a cold `--features semantic` Zerocache for the agent-showcase demo.
# Run from anywhere; resolves the repo root relative to this script.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# Prefer a release build (fast local embedder); fall back to debug.
BIN=""
for c in target/release/zerocache-http target/release/zerocache-http.exe \
         target/debug/zerocache-http target/debug/zerocache-http.exe; do
  [ -x "./$c" ] && { BIN="./$c"; break; }
done
[ -n "$BIN" ] || {
  echo "build it first:  ~/.cargo/bin/cargo build --release -p zerocache-http --features semantic" >&2
  exit 1
}
echo "starting $BIN" >&2

rm -rf ./data   # start cold

ZEROCACHE_SEMANTIC=1 \
ZEROCACHE_SEMANTIC_THRESHOLD=0.92 \
ZEROCACHE_SEMANTIC_MATCH_UNIT=last-user \
RUST_LOG=warn \
"$BIN"
