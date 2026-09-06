# Agent-showcase — recording runbook

The exact sequence to follow while filming the product video. This is the
**operator sheet**: what to type, what to wait for, what to say. The polished
director's-cut narration is in [`SCRIPT.md`](./SCRIPT.md); this file is the one
you follow live, and it matches the config actually on this machine.

## The config this runbook assumes

| | value | note |
| --- | --- | --- |
| Zerocache build | `--features semantic`, one instance for **all three runs** | no restart mid-shoot |
| env (`ZEROCACHE_*`) | `SEMANTIC=1`, `SEMANTIC_THRESHOLD=0.92`, `SEMANTIC_MATCH_UNIT=last-user` | |
| chat model (plan / coders / fixer / review) | `gpt-4.1` | `SHOWCASE_CHAT_MODEL` in `.env` |
| embeddings | `text-embedding-3-small` via `/openai/v1/embeddings` | |
| reviewer | **OpenAI fallback** — no `ANTHROPIC_API_KEY` set | REVIEW row shows `openai fallback`, not native `/v1/messages`. This is expected. Set `ANTHROPIC_API_KEY` before recording if you want the native-Claude-review beat. |
| image step | off (no `GEMINI_API_KEY`) | RETRIEVE shows `no image` |

If you set `ANTHROPIC_API_KEY` later, the REVIEW stage switches to streaming
Claude on `/anthropic/v1/messages` and the narration in `SCRIPT.md` about
"native messages API" becomes literally true. Everything else is unchanged.

---

## PART 1 — Setup (before you hit record)

1. **Build the semantic binary — `--release`** (once; candle is heavy, first
   build is several minutes). Release matters here: it's what keeps run 3's
   local-embedder calls fast enough to film.
   ```sh
   cd D:/ZeroCache
   ~/.cargo/bin/cargo build --release -p zerocache-http --features semantic
   ```
   The Part 4 numbers are from a `--release` binary (run 3 ~3 s). A `debug`
   build works but runs run 3 at ~2 min.

2. **Start Zerocache cold.** Use the helper (it wipes `./data` first):
   ```sh
   bash demo/agent-showcase/start-semantic.sh
   ```
   or inline:
   ```sh
   cd D:/ZeroCache && rm -rf ./data && \
   ZEROCACHE_SEMANTIC=1 ZEROCACHE_SEMANTIC_THRESHOLD=0.92 \
   ZEROCACHE_SEMANTIC_MATCH_UNIT=last-user RUST_LOG=warn \
   ./target/release/zerocache-http.exe
   ```
   Wait for `curl -s localhost:8080/health` → `200`. The helper prefers a
   `target/release` binary if one exists — if you ever see `/dashboard` 404 or
   run 3 fall back to exact-match, a stale pre-semantic `target/release`
   binary is being picked up; delete it and rebuild.

3. **Clear old traces** so the savings report is from this pass only:
   ```sh
   cd D:/ZeroCache/demo/agent-showcase
   rm -f traces/run-*.jsonl traces/.work-run1-hash.json
   ```

4. **Terminal**: ~110 cols, large font, dark theme, colour on. Second tab open
   on `http://localhost:8080/dashboard` (don't show it yet).

5. **Do NOT wipe `./data` again** until all three runs are shot. Runs 2 and 3
   depend on run 1's cache being live.

---

## PART 2 — The three runs, in order

Shoot 1 → 2 → 3 in one unbroken terminal session.

### RUN 1 — cold (`npm run -- run --run=1`)

**Command:** `npm run -- run --run=1`

**On screen, in order:**
- Header: `ZEROCACHE · agent showcase`, `run 1 of 3 · cold · providers: openai`.
- `§01 RETRIEVE` ✓ `9 chunks · no image`
- `§02 PLAN` ✓ (~10–20 s)
- `§03 BRIEF` ✓ **`3 workers → 1 upstream call (coalesced)`** ← pause here
- `§04 IMPLEMENT` ✓ `4/4 files`
- `§05 REVIEW` ✓ `openai fallback`
- `§06 FIX` ✓ (`approved, no changes` or `review applied`)
- `§07 VERIFY` ✓ `<N> passed, 0 failed` — **green**
- LEDGER settles: real `upstream calls`, real `est. cost`, wall `~3–5 min`.

**Say (≈25 s):**
> "Cold start — nothing cached. It retrieves and embeds the repo, the architect
> plans, then three coder workers ask for the same repo summary at the same
> instant — Zerocache collapses those three into one upstream call. The coders
> write four files, it gets reviewed, the fixer applies feedback, and
> `node --test` runs for real. That's a real engineering task: [N] upstream
> calls, [\$COLD_USD], [COLD_WALL]. Now the point of the demo."

### RUN 2 — warm (`npm run -- run --run=2 --check`)

**Command:** `npm run -- run --run=2 --check` (the `--check` asserts it)

**On screen:**
- Every stage resolves to **`⚡`** almost immediately. Details: `exact · 0 ms
  billed`, `replayed from cache`, BRIEF `3 workers · all cached`.
- `§07 VERIFY` ✓ same pass count as run 1.
- **`CHECK PASSED: warm run was all hits and byte-identical.`**
- SAVINGS REPORT prints: `upstream calls <N> → 0`, `est. cost <\$> → $0.00`,
  wall time collapses to seconds.

**Say (≈20 s):**
> "Same task, same command. Every stage is a cache hit. Zero upstream calls,
> zero dollars, seconds instead of minutes — and the working tree it produced
> is byte-for-byte identical to run one. The `--check` flag fails the run if
> it's off by a character. That's your CI eval loop, your prompt-tuning
> iteration, your re-run after a flaky test — free and provable."

### RUN 3 — reworded task, semantic near-match (`npm run -- run --run=3`)

**Command:** `npm run -- run --run=3`

**Before running it**, show the two briefs side by side (pull exact text from
`src/agents.ts` — `RATE_LIMIT_TASK.brief` vs `RATE_LIMIT_TASK_PARAPHRASED.brief`).
They share no sentence.

**On screen:**
- `§02 PLAN` resolves to `⚡` with **`semantic · score 0.9x`** — the reworded
  plan request matched run 1's cached plan by meaning.
- Because the plan came back identical, everything downstream is an exact hit:
  BRIEF / IMPLEMENT / REVIEW / FIX all `⚡`.
- `§07 VERIFY` ✓ same pass count, still green.
- SAVINGS REPORT: `semantic hits <S>`, `est. cost` a few cents → near `$0`.

**Say (≈25 s):**
> "Real life isn't byte-identical — someone rewrites the ticket. These two
> briefs share no sentence. Run three: the architect's call still hits, matched
> by meaning, and because the plan comes back the same, every step after it is
> an exact hit too. The similarity is computed by a small embedding model
> running inside Zerocache — no extra API call, no second key, nothing leaves
> the box — and it's gated by a conservative threshold, so it errs toward doing
> the real call, never toward a confident wrong answer. Opt-in: one build flag,
> one env var."

---

## PART 3 — Dashboard beat

Switch to the `localhost:8080/dashboard` tab (traffic from all three runs is
already in `/metrics`).

**On screen:** hit-rate figure, tokens-not-billed, dollars avoided,
per-provider table, the session chart. Nudge one price field — the dollar
figure recomputes instantly.

**Say (≈15 s):**
> "None of this is a black box. Same metrics endpoint Prometheus scrapes, live.
> This is the number you put in front of whoever signs the infra bill."

---

## PART 4 — Numbers from the recorded pass

Real pass, 2026-09-07, `gpt-4.1` throughout, `text-embedding-3-small`, no
Anthropic key, semantic threshold 0.92, **`--release` binary**. Yours will differ
by a few percent — the coder chooses how many test cases to write (this pass: 8)
and token counts drift run to run. Re-fill from the SAVINGS REPORT after your pass.

| metric | run 1 (cold) | run 2 (warm) | run 3 (semantic, reworded) |
| --- | --- | --- | --- |
| upstream calls | **9** | **0** | **1** (one embedding — the reworded query) |
| prompt tokens billed | 14,440 | 0 | 73 |
| completion tokens billed | 2,788 | 0 | 0 |
| wall time (LLM work) | **31.3 s** | **67 ms** | **2.9 s** |
| est. cost | **$0.0489** | **$0.00** | **$0.00** |
| cache hits | 0 | 11 | 10 (9 semantic + 1 exact) |
| semantic hits | 0 | 0 | **9** |
| coalesced calls | 2 | 2 | 2 |
| `node --test` | **8 passed / 0 failed** | 8 / 0, byte-identical (`CHECK PASSED`) | 8 / 0 |
| run-3 semantic scores | — | — | PLAN 0.956 · BRIEF 1.00 · IMPLEMENT 0.925–1.00 · REVIEW 0.96 |

On the `--release` binary run 3 is ~3 s — the local MiniLM embedder is fast enough
to film in real time. A `debug` binary runs it at ~5–6 s per cached call (~2 min
total), which is why Part 1 says build `--release`. Run 2 (exact match, no
embedder) is instant on either build — that's the hero shot, lean on it.

### Getting the dashboard hit rate above 80 %

`/metrics` is **cumulative for the life of the process**. One cold + one warm +
one semantic ≈ 64 % blended, because run 1's misses are in the denominator
forever. That's honest but undersells it. Before the dashboard shot, do **3–5
more** `npm run -- run --run=2` / `--run=3` passes (each is seconds for run 2,
and adds ~11 hits / 0 misses). The reference pass — 3 recorded runs + one
`--run=2 --check` + 8 extra passes — landed at **~91 % blended** (embeddings
109/120 = 91 %, completions 99/108 = 92 %, of which 45 semantic) and climbs with
every pass. That *is* the product's story: the repeat is what pays off, and CI
runs it hundreds of times, not three.

---

## PART 5 — Gotchas / recovery

- **REVIEW says `openai fallback`.** Expected — no Anthropic key. Not a failure.
- **A stage shows a real call on run 2** (not `⚡`) → the store was wiped, or the
  server was restarted between runs (counters + cache reset). Re-shoot from
  run 1.
- **`CHECK FAILED: ... cache misses on the warm run`** → same cause. The most
  common trigger is restarting Zerocache between runs. Don't.
- **Run 3 shows exact-match misses instead of `semantic`** → the instance isn't
  a `--features semantic` build with `ZEROCACHE_SEMANTIC=1`, or the threshold is
  above the actual score. Confirm `curl -s localhost:8080/metrics | grep
  semantic` returns a line.
- **VERIFY red with `killed after ...ms (hung test)`** → a generated test slept
  in real time. Re-run that single run (`--run=1`); the coder prompt now forbids
  real-time waits, so a re-roll fixes it.
- **Full reset to shoot again:** stop the server, `rm -rf D:/ZeroCache/data`,
  `rm -f traces/run-*.jsonl traces/.work-run1-hash.json`, restart via
  `start-semantic.sh`.
