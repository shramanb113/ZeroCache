# Sweep 1: pgvector OSS repos (2026-12-01)

Local notes for the M0 aggregate post. `zerocache migrate scan` run over 41 public repos (TS/Python/SQL only; Java, Go and Dart code was out of scope). **The sample is not representative**: GitHub topic search `pgvector` + `rag` or `supabase`, 5-3000 stars, pushed in 2026, non-fork, hand-trimmed to repos the scanner can read. Mostly side projects and agent-memory tools, not production SaaS. 35 of 40 scanned repos had pgvector schema evidence (column or index); numbers below are of those 35. A 41st repo had no readable files.

| Finding | Repos |
|---|---|
| Plain `vector` type (any dims) | 33 of 35 (94%) |
| `halfvec` (found in code; one more only in docs) | 1 of 35 |
| HNSW or IVFFlat index | 31 of 35 (88%) |
| Index plus plain `vector`: a move to a >2,000-dim model needs `halfvec` or fewer dims | 29 of 35 (82%) |
| `vector_*_ops` index that must be recreated for `halfvec` | 29 of 35 (82%) |
| SQL search function or `.rpc()` call that takes the vector type | 19 of 35 (54%) |
| More than one embedding model referenced | 20 of 35 (57%) |
| Dimension encoded in 2+ places | 31 of 35 (88%) |

Dimensions in use: 1536 (18 repos), 768 (10), 1024 (9), 384 (4), 3072 (1). Models: `text-embedding-3-small` 23 repos, `text-embedding-3-large` 12, `all-MiniLM-L6-v2` 7, `bge-*` family ~10, `gemini-embedding-001` 5.

## Honest reading

- "index-dimension-limit" is a **forecast**, not a defect: it says what happens on a move to a >2,000-dim model such as 3-large. Only 1 repo already uses 3072 (as `vector`, with an `ivfflat` index; **verify by hand, this is the one that would actually fail today**).
- "Dimension encoded in 2+ places" is nearly always true by construction (column plus function), so it is a weak headline.
- The sharper lines for a post: only 1 of 35 uses `halfvec`; 54% have search functions typed to the current vector; more than half already mix models.
- Pattern matching: dimensions below 16 are downgraded to `verify`; model names may carry suffix noise (`bge-m3-q8_0`). No manual precision check has been done yet.

## Before publishing

1. **Spot-check done once (2026-12-01), not a measured precision.** An independent grep over the same repos found three defects, all fixed test-first and re-run: symbolic dimensions (`Vector(VECTOR_DIM)`) were missed; `RETURNS vector(N)` and function-local variables made functions look like search functions; findings inside test code counted as live sites. Headline numbers did not move. Still unmeasured: a hand-labelled precision/recall figure; do that on ~10 repos before quoting one in a post.
1b. **A first version of this note said nobody used `halfvec`. That was wrong:** an independent grep found one repo using it with a variable dimension the scanner couldn't read. Fixed test-first and re-run. Lesson: verify every headline number with a second method before posting.
1b. **An earlier version said nobody used `halfvec`. That was wrong.** An independent grep found one repo using it with a variable dimension the scanner couldn't read. Fixed test-first and re-run. Lesson: check every headline number with a second method before posting.
2. Say plainly what the sample is. No repo is named without the maintainer's agreement.
3. Re-run after the rule fixes above; raw per-repo JSON lives in the scratchpad, not the repo.
