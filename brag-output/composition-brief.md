# Hyperframes Composition Brief: Zerocache

## Objective
Short launch-style brag video for Zerocache — a Series A pitch-deck parody, played straight, about cutting the cost and workload of re-running agents in CI.

## Output
- Composition directory: `brag-output/composition/`
- Rendered video: `brag-output/brag.mp4`
- Format: landscape — 1920x1080
- Duration: 22.5 s

## Source Material
- Project root: `D:\ZeroCache`
- Primary files read: `README.md`, `site/src/pages/index.astro`, `site/src/styles/tokens.css`, `demo/agent-showcase/{README.md,SCRIPT.md,src/render.ts,traces/*.jsonl}`
- Product name: Zerocache
- Tagline / strongest claim: "Stop paying to re-run LLM calls you've already made." — run it once, every run after that is free
- Key UI moment to recreate: the agent-showcase terminal board (`§01 retrieve … §07 verify`, rust `§NN` numerals, ⚡ cache-hit glyph), cold run vs cached run
- Copy that must appear verbatim:
  - "Every CI run re-pays for the last one."
  - "The ask: $0.00" / "Every run after the first is free."
  - "CI run 1 — cold" / "CI run 2 — cached"
  - "35,186 tokens not billed", "29× faster (49.1 s vs 1.7 s)", "$0.0003 avg cost per run" + the "300 runs/wk" assumption label
  - "Self-hosted. One base_url swap."
  - "Parody deck. Numbers are real."

## Creative Direction
- Tone preset: yc-parody
- Creative direction: straight-faced Series A investor pitch deck for reducing agent CI cost — ask, traction, unit economics, and a footnote admitting it is a parody
- Interpretation: hard cuts, one claim per slide, sentence-case heavy sans for claims, mono for every number, no winking
- Angle / Hook / Punchline: see `brag-plan.md`
- Avoid: generic SaaS language; abstract filler; invented investors, firms, or funding amounts; claiming tests pass (traces show 7/9) or byte-identical output; any number not in the plan's verified table

## Visual Identity
- Background `#100F0D`, surface `#18160F`, text `#F2EEE6`, muted `#8A8578`, accent rust `#C4622F`, hit green `#3FA372`, miss amber `#B8842E`; faint 26px dot grid
- Display font IBM Plex Sans 700; body/numbers IBM Plex Mono (both bundled locally from `site/node_modules/@fontsource`)
- Avoid glyphs outside the Latin subset (no →, ⚡, ✓ as text): use inline SVG for bolt/check

## Storyboard
Use `brag-plan.md` as the creative contract.
1. The Receipt (hook) — 3.7s — headline + 3 receipt rows at 1.60/2.12/2.65
2. The Ask — 3.6s — "$0.00" slams at 5.80
3. Traction — 5.8s — two boards; run 2 ⚡ cascade at 9.50
4. Unit Economics — 4.8s — 3 stat cards at 13.18/14.22/15.28
5. Closing Slide — 4.6s — ZEROCACHE slam at 17.91; parody footnote holds to the end

## Audio  (revised 2026-09-19)
- Audio role: driving hard-techno bed with sparse dry SFX on top
- Music: `assets/music/techno-bed.mp3` — original synthesized track from `brag-output/music/techno.py` (~144 BPM, tempo-mapped so drops land on 5.80 / 9.50 / 17.91; baked fade-in 30 ms, fade-out 21.3-22.5 s), `data-volume` 0.5
- Music cue guidance: composed to the picture; no external preset (bundled vol-11 track and its cue JSON were removed)
- Audio-reactive treatment: subtle — per-frame RMS of the new bed (`assets/data/rms.js`) breathes the background glow
- SFX: unchanged — click_003 ticks (1.60/2.12/2.65) · impactSoft_medium_001 ($0.00) · click_002 (⚡ cascade) · ui/click2 (first + last stat card) · impactBell_heavy_000 (wordmark)
- Thumbnail: keep `brag.jpg` (6.9 s `$0.00` frame) baked as frame 0

## Hyperframes Instructions
Domain skills are not installed; the CLI's own `hyperframes docs` + scaffold `AGENTS.md` rules were used instead (one paused root timeline on `window.__timelines`, `.clip` + `data-start`/`data-duration`, deterministic only). Run `hyperframes check` before render.
