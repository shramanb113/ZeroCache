# Brag Plan: Zerocache

## What is this app?
A self-hosted caching proxy for LLM and embedding APIs: swap one `base_url`, and any deterministic call an agent has already paid for comes back in ~1 ms at $0.00 instead of being re-billed.

## The angle
A **Series A pitch-deck parody, played completely straight** — for the one audience that feels this pain every push: people whose CI re-runs an agent pipeline all week. The deck has a "The ask" slide, a "Traction" slide, a "Unit economics" slide. The joke is that the product's whole thesis is *zero*, so the funding ask is **$0.00** — "every run after the first is free" — and every number in the deck is a real one from this repo's own agent-showcase traces. The closing footnote says so out loud: *"Parody deck. Numbers are real."* No investor names, no fake raise, no real firms.

The specific claim: an autonomous coding-agent run (plan → 3 parallel coders → review → fix → verify) costs real money once. Re-run it in CI — identical task — and **all 15 model/embedding calls are served from cache: 0 upstream calls, $0.0000, 35,186 tokens not billed, 1.7 s instead of 49.1 s.**

## Hook (first 2-3 seconds)
Ink-black slide, mono eyebrow `ZEROCACHE · SERIES A · CONFIDENTIAL`. Big line, stated seriously:
**"Every CI run re-pays for the last one."**
Under it, a ledger accrues on the beat: `CI run #1  $0.0874` / `#2  $0.0874` / `#3  $0.0874` — the same number, three times, like a receipt printer that can't stop.

## Key moments (the middle)
- **The ask slide.** "The ask: $0.00" slams in on a strong beat. Sub: "Every run after the first is free."
- **Traction = the real product.** The agent-showcase terminal board, recreated: seven stages (`retrieve · plan · brief · implement · review · repair · verify`). Left panel **CI run 1 — cold**: a stopwatch races to `49.1 s`, ledger settles at `11 upstream · $0.0874`. Right panel **CI run 2 — cached**: on the strong beat all seven rows snap to ⚡ within a blink, ledger `0 upstream · $0.0000 · 1.7 s`.
- **Unit economics.** Three stat cards land one by one: `35,186 tokens not billed` (run 2) · `29× faster  49.1 s → 1.7 s` · `$0.0003 avg cost per run @ 300 runs/wk`. A footnote labels the 300 as an assumption.

## Outro / punchline
Hard cut to ink. `ZEROCACHE` slams in on the strongest cue, with the site's CacheKey hash strip resolving beneath it. Tagline: "Self-hosted. One base_url swap." Then a URL that implies legitimacy — `github.com/shramanb113/ZeroCache` — and the footnote: **"Parody deck. Numbers are real."**

## User flow worth showing
1. **Entry:** CI kicks off the agent task the first time — real API calls, the board fills stage by stage, ledger reads $0.0874 / 49.1 s.
2. **Key action:** CI re-runs the identical task on the next push — nothing about the request changed.
3. **Result:** every stage snaps to ⚡ cache hit; 0 upstream calls; $0.0000; 1.7 s.

(Source: `demo/agent-showcase/` — `src/render.ts` board, `traces/run-cold.jsonl` / `run-warm.jsonl`.)

## Verified numbers (computed from `demo/agent-showcase/traces/*.jsonl` on disk, 2026-09-18)
| | run 1 cold | run 2 cached | run 3 reworded |
| --- | --- | --- | --- |
| model + embedding calls | 15 | 15 | 15 |
| billed upstream calls | 11 | **0** | 1 (a 73-token re-embed) |
| cost (trace `usd` sum) | $0.0874 | **$0.0000** | $0.0000 |
| billed tokens | 24,156 prompt + 5,171 completion = 29,327 | 0 | 73 |
| tokens *not billed* | 2 semantic hits only | **29,206 + 5,980 = 35,186** | 29,206 + 5,980 |
| wall time (final trace `t`) | 49.1 s | **1.7 s** | 5.6 s |
| hit kind | — | 13 exact + 2 semantic | 1 exact + 13 semantic |

Derived: 49123 ÷ 1688 = **29×**. `$0.0874 ÷ 300 = $0.000291 → $0.0003` avg/run — **an assumption (300 runs/wk), shown as one on screen.**
**Do NOT claim:** "tests pass" (the traces record `tests 7/9` on all three runs) or "byte-identical" (not asserted by these traces). Avoid the `SCRIPT.md` figures (9 calls / ~$0.05 / 31 s / 67 ms) — they are from a different reference pass and disagree with the traces.

## Tone
- Preset: `yc-parody`
- Creative direction: *"Series A investor funding" — a straight-faced pitch deck for cutting agent CI cost: ask, traction, unit economics, and a footnote admitting it's a parody* (user's brief: reduce agents' CI workload, save tokens and cost, look like a Series A funding pitch)
- Interpretation: hard cuts, sentence-case heavy sans for claims, mono for every number, one claim per slide, zero winking — the absurdity is asking for $0.00 while quoting real receipts.

## Format: landscape — 1920x1080
## Duration: 22.5 s

## Visual identity (from the project — site `tokens.css`)
- Background: `#100F0D` (ink), panels `#18160F` (surface), faint dot grid `rgba(242,238,230,0.045)` at 26px
- Accent: `#C4622F` (rust) — section numerals, CTAs; `#3FA372` (hit green) for ⚡/✓ and $0.00; `#B8842E` (miss amber) for the cold run's cost
- Text: `#F2EEE6` (paper); muted `#8A8578`
- Display font: IBM Plex Sans (700 headlines)
- Body font: IBM Plex Mono (numbers, board, eyebrows)
- Strongest visual element: the agent-showcase terminal board (`§01 retrieve … ⚡`) with rust `§NN` numerals, plus the `CacheKey` hash strip

## Share copy (draft)
Series A pitch: our ask is $0.00. Re-run the same agent in CI and it costs $0.0000 — 15/15 calls from cache, 35k tokens not billed, 49s → 1.7s. Parody deck, real numbers. github.com/shramanb113/ZeroCache

## Audio direction  (revised 2026-09-19: user asked for "fast paced techno, not generic")
- Role: driving hard-techno bed; the deadpan pitch-deck visuals against a relentless club track is the joke. SFX stay sparse on top.
- Music: **original, synthesized track** (`music/techno.py`, numpy/scipy, seeded, no samples, no licensing) -> `assets/music/techno-bed.mp3`. ~144 BPM, A phrygian. Hard distorted kick (4x4), sidechained offbeat sub-bass, 303-style acid line with a slow filter sweep, 3+3+2 rim ticks, syncopated minor-b9 chord stabs with ping-pong echo, reverse crashes, accelerating snare rolls.
- Composed *to the picture* (a tempo map anchored on the three video hits, so they land on exact frames):
  - 0.0-3.7 s hook: muffled heartbeat kick + dark detuned drone, hat crescendo
  - 3.7-5.80 s: snare roll + riser into a ~65 ms vacuum, then **DROP 1 at 5.80** ("$0.00" slam)
  - 7.3-9.50 s: acid enters filtered while run 1 fills; 16th-snare fill, vacuum, **DROP 2 at 9.50** (run 2 snaps to ⚡)
  - 9.5-17.9 s: full groove, chord stabs join from ~13 s (stat cards), riser into the last hit
  - **17.91 s**: boom + big chord + crash on the ZEROCACHE slam; kick keeps driving under the closing slide; fade 21.3-22.5
- Music treatment: mastered to ~-14 LUFS, then `data-volume` 0.5; final mix measures -20.7 LUFS, peak -2.2 dBFS.
- Music cue guidance: bundled cue presets no longer apply (not a bundled track). Cues are by construction: strong hits at 5.80 / 9.50 / 17.91 (same three beat-locks as before).
- Audio-reactive treatment: subtle; RMS of the new bed (`assets/data/rms.js`, 5-frame smoothed) breathes the rust glow. No waveform visuals, no strobing.
- SFX posture: unchanged and sparse (ticks, $0.00 hit, run-2 click, first/last card, wordmark bell).
- Restraint rule: the music is loud in character, not in level; it must never bury the SFX or the on-screen numbers.

## Storyboard

### Scene 1 — The Receipt (hook) — 3.7s  (0.0 → 3.7)
Ink slide with dot grid. Mono eyebrow `ZEROCACHE · SERIES A · CONFIDENTIAL` (rust). Headline "Every CI run re-pays for the last one." enters fast (0.4 s) and holds ≥2.4 s settled. Below it a receipt ledger accrues: `CI run #1  $0.0874`, `CI run #2  $0.0874`, `CI run #3  $0.0874` (amber numbers), one row per beat.
Sequential/interaction: yes — 3 ledger rows print one by one at 1.60 / 2.12 / 2.65 (numbers repeat, so beat-per-row is fine; hold on the full ledger to the cut).
Audio intent: dry, slightly ominous office hum — a bill that keeps arriving.
Audio-coupled idea: a soft tick per ledger row (very quiet).
Music: bed fades in from 0.
Transition mood: hard cut on strong cue 3.70 → Scene 2

### Scene 2 — The Ask — 3.6s  (3.7 → 7.3)
Slide. Eyebrow `§ 02 · THE ASK`. Label "Series A — the ask:" then **"$0.00"** slams in huge in hit-green on strong cue 5.80. Sub: "Every run after the first is free." (settled ≥2.1 s before the cut).
Sequential/interaction: none.
Audio intent: the first real payoff; confident and dry.
Audio-coupled idea: one restrained reveal hit on "$0.00".
Transition mood: hard cut → Scene 3

### Scene 3 — Traction (the working product) — 5.8s  (7.3 → 13.1)
Two terminal-board panels side by side, real stage names and glyphs from `demo/agent-showcase/src/render.ts` (`§01 retrieve … §07 verify`, rust numerals). Left header `CI run 1 — cold` (amber): rows show ● running → ✓ while a stopwatch races 0 → 49.1 s; ledger settles `11 upstream · $0.0874`. Right header `CI run 2 — cached` (green): pending dots until strong cue 9.50, then all seven rows snap to ⚡ in a quick cascade; ledger `0 upstream · $0.0000 · 1.7 s`, plus `15/15 calls served from cache`. Hold ≥3 s on the final state.
Sequential/interaction: yes — left panel fills over 7.5–9.3 s (non-text glyph flips, per-beat OK); right panel's seven ⚡ land in a ~0.25 s cascade at 9.50. Only the final ledger lines are reading text; they hold 3+ s.
Audio intent: tension resolving into a clean "click".
Audio-coupled idea: one interface switch/click on the ⚡ cascade.
Transition mood: hard cut → Scene 4

### Scene 4 — Unit Economics — 4.8s  (13.1 → 17.9)
Eyebrow `§ 04 · UNIT ECONOMICS`. Three cards arrive one by one, on every other beat: **35,186** "tokens not billed on run 2" (13.18) · **29×** "faster — 49.1 s → 1.7 s" (14.22) · **$0.0003** "avg cost per run, if CI runs it 300×/wk" (15.28). Small mono footnote under the set: `assumes 300 runs/wk — your CI, your number`. Full set holds ≥2.6 s.
Sequential/interaction: yes — 3 stat cards, each ≥1 s apart (text), then hold the full set.
Audio intent: numbers landing like a slide-deck build.
Audio-coupled idea: card sounds on the first and last card only.
Transition mood: hard cut on strong cue 17.91 → Scene 5

### Scene 5 — Closing Slide — 4.6s  (17.9 → 22.5)
Ink. `ZEROCACHE` slams in on 17.91 (rust hash-strip `CacheKey 7f83b165…` resolving beneath). 19.0: "Self-hosted. One base_url swap." 20.4: `github.com/shramanb113/ZeroCache` and, smaller, "Parody deck. Numbers are real." (holds ≥1.8 s). Music fades out.
Sequential/interaction: none (staggered fade-ups).
Audio intent: the confident sign-off; let one low bell ring under the fade.
Audio-coupled idea: single logo hit on 17.91.
Music: fade 21.4 → 22.5.
Transition mood: end (fade to ink)

**Music mood for this video:** relentless hard techno against a deadpan deck (revised from warm corporate)
**Audio summary:** an original ~144 BPM techno track built around the three hits (two drops and a final slam), with the same four dry SFX cues on top, fading out under the footnote.


## Thumbnail
Unchanged by the music revision: `brag.jpg` (the settled `$0.00` frame at 6.9 s) stays the poster and is baked as frame 0. The previous cut is kept as `brag-v1-happy-beats.mp4`.
