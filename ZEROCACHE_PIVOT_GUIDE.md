# ZeroCache Pivot Guide: Embedding Model Migration Without Downtime

Owner: Shraman (@shramanb113) · Written: 2026-12-01 · Revised after design review: 2026-12-01 · Repo: `shramanb113/ZeroCache` (branch `master`, HEAD `7242c0b`)

Confidence tags: **[Certain]** verified in code or primary docs, **[Likely]** strong evidence or experience, **[Guessing]** judgment call, revisit with data.

> This revision supersedes the first draft. The design was grilled and settled on 2026-12-01; §12 lists exactly what changed and why.

---

## 0. TL;DR

- **Goal:** get replies from YC founders. The project is an outreach and proof-of-work artifact first; product adoption is optional. Every scope decision below is judged by "does it help produce a credible artifact a founder will answer?"
- **Positioning:** *ZeroCache: switch embedding models without downtime.* A Rust CLI that re-embeds a pgvector corpus into a new model, keeps it in sync with live writes, proves the new index with a shadow report, and switches with rollback.
- **Design:** **expand/contract** with a **side table** in a dedicated `zerocache` schema. The old column keeps serving; the app flips one config value; ZeroCache never swaps anything underneath it.
- **Repo:** new workspace member `zerocache-migrate`, depending only on `zerocache-ports` + the existing provider adapters. No engine extraction, no gateway feature-gating, no proxy changes. README leads with migration; the gateway moves under "Also included".
- **Hook:** `scan` (read-only, works on a stranger's public repo) is the first-touch artifact. Public proof-of-work posts come before DMs.
- **Timeline:** ~7 weeks alongside DSA, with a stop rule after the first 10 DMs.

---

## 1. How we got here (decision log)

| # | Question | Conclusion |
|---|---|---|
| 1 | How do I become a good Rust software designer for YC roles? | No one hires a "Rust designer". YC startups hire Rust engineers whose public code and merged PRs show design judgment. Use ZeroCache as the proof artifact. Learning track in §9. |
| 2 | Can I market ZeroCache to YC companies by tweaking it? | Don't fork per company. One core, a per-company **proof run** on their public repo with measured numbers. |
| 3 | "Save tokens" is a weak pitch. Find a pain that's relevant and unsolved. | Incremental re-indexing is **already crowded** (CocoIndex, Steadlith, Cairn, LangChain Indexing API). **Embedding model migration** is solved only as tutorials and hand-rolled scripts. Pivot there. |
| 4 | How do I pivot my current repo? | Audit (§3), then a design review (2026-12-01) that produced §4–§6. |

### Evidence for the pivot

- Model deprecations force migrations on short notice. One team's model was deprecated overnight and they had 48 hours to re-embed everything with zero downtime ([humzakt.github.io](https://humzakt.github.io/blog/rag-embedding-migration-zero-downtime.html)).
- The vector DBs' own answer is a tutorial: blue-green collections, dual writes, background re-embed, then flip ([Qdrant docs](https://qdrant.tech/documentation/tutorials-operations/embedding-model-migration/)). Every team re-implements it per store.
- The known failure mode: live traffic keeps mutating the corpus while the backlog re-embeds ([tianpan.co, Jul 2026](https://tianpan.co/blog/2026-07-05-retiring-an-embedding-model-reindex-without-downtime)).
- Research exists for bridging old/new vector spaces during upgrades (Drift-Adapter, EMNLP 2025, [arXiv 2509.23471](https://arxiv.org/abs/2509.23471)). A v2 idea, not v1.
- Why *not* incremental re-indexing: [CocoIndex](https://dev.to/andrew-ooo/cocoindex-review-incremental-rag-engine-for-ai-agents-248b) already reprocesses only deltas; [Steadlith](https://pypi.org/project/steadlith/) and [Cairn](https://pypi.org/project/cairn-rag/) ship content-defined chunking with embedding reuse.

**Honest risk [Likely]:** migrations happen 1–2× a year per company. Episodic as a *product*, but an excellent *outreach hook* and portfolio piece: "you're on model X; here's what moving to Y involves, already scanned against your repo."

**Unverified [Certain: not yet checked]:** that enough YC companies have public repos using pgvector. A first web search found leads (YC's open-source directory, Lantern, Firecrawl, ParadeDB) but no verified list. M0 settles this (§6).

---

## 2. Positioning

**One-liner:** Switch embedding models without downtime.

**Sub-line:** Re-embed your pgvector corpus in the background, keep it in sync with live writes, see a shadow retrieval report before you flip, roll back any time.

**Who it's for:** teams running RAG on Postgres/pgvector (including Supabase) who must move from model A to model B (deprecation, cost, quality).

**What it is not (v1):** not a general LLM gateway, not a semantic cache, not a vector database, not multi-store, not a chunking tool.

---

## 3. Repo audit (as of `7242c0b`)

### 3.1 Current state [Certain]

- ~22k lines of Rust across 15 crates. Largest files: `zerocache-http/src/completion.rs` (2,931), `app.rs` (2,915), `main.rs` (1,807), `config.rs` (1,012), `messages.rs` (903).
- README positions it as *"a self-hosted caching proxy for LLM and embedding APIs"*. README demo table still has `_TBD_` numbers.
- The code drifted far past the original "strictly an embedding cache" PRD.

### 3.2 Findings that shape the pivot

1. **Scope drift into a crowded market [Likely].** As an LLM caching gateway it competes with Helicone, Portkey and LiteLLM. The completion code is good engineering; it's the wrong headline.
2. **The cache cannot drive a backfill [Certain].** `EmbeddingStore` is `CacheKey -> Vec<f32>`; source text is never stored. Backfill reads text from the user's database.
3. **A proxy can't dual-write [Certain].** It sees embed calls, never vector-store writes. Migration needs a component that talks to Postgres directly.
4. **The cache is not what makes a backfill resumable [Certain, from design review].** The checkpoint lives in Postgres and `src_hash` makes catchup cheap. The new model's vectors are never in the cache. Coupling to it would force `owner_id` (a hash of the app's API key), `cache_scope` and adapter version to match exactly or silently degrade to full price. So `migrate` does not use it in v1.
5. **Column swaps and aliases are not transparent to a stranger's app [Certain].** The app's own SQL encodes the vector type and dimension (`vector(1536)` RPC arguments, ORM column types, `<=>` against `vector` vs `halfvec`). A rename-and-alias cutover cannot fix that, so v1 does not promise it.

### 3.3 Keep / add

| Action | Components |
|---|---|
| **Keep untouched** | Everything existing: gateway surfaces, adapters, dashboard, CI. Not deleted, not feature-gated. |
| **Reuse** | `zerocache-ports` (`EmbeddingProvider`), provider adapters (`openai`, `gemini`, `mistral`), `zerocache-core` text canonicalization for `src_hash`. |
| **Add** | `zerocache-migrate` (lib + CLI), `MIGRATE.md`, `demo/migration/`, README hero rewrite. |

---

## 4. Product spec (v1)

### 4.1 User flow

```text
0. zerocache migrate scan ./app   → read-only report from a repo: model refs, vector(N) types, match_* functions, ORM columns, index defs
1. zerocache migrate plan         → (run locally by the user) rows, tokens, $ estimate, ETA, dim/index warnings, GRANTs for a least-privilege role
2. zerocache migrate start        → creates the zerocache schema, state row, side table
3. zerocache migrate backfill     → resumable, rate-limited re-embed into the side table
4. zerocache migrate catchup | watch   → hash-diff sweep; watch keeps it synced until finalize
5. zerocache migrate shadow       → report: old vs new on synthetic (and optional real) queries
6. zerocache migrate index        → HNSW built CONCURRENTLY on the side table; gated on completeness
7. zerocache migrate switch       → records that the app now reads the new vectors (the app flips its own config)
8. zerocache migrate rollback     → back to the old column (until finalize)
9. zerocache migrate finalize --confirm <id>  → fold side table into the main table, drop old column
   zerocache migrate status [--json]           → state, progress %, ETA, spend so far
```

### 4.2 Requirements

- **R1 Zero downtime:** reads and writes keep working the whole time. The old column serves until the app flips.
- **R2 Resumable:** `kill -9` at any point; rerun continues; no row is lost or written twice. A crash between the provider's reply and the database commit loses at most that one page of paid work, so billing is bounded by rows plus one page per crash, not exactly once. A smaller `batch_size` shrinks that loss.
- **R3 Rate-limit safe:** token bucket + honor `Retry-After` on 429.
- **R4 Safe switch (replaces "consistent cutover"):** completeness gates are enforced by ZeroCache; the app-side flip is the app's deploy, and `scan` lists every site it touches.
- **R5 Reversible:** rollback is a revert of the app config. The old column is untouched until `finalize`.
- **R6 Observable:** `status` and `--json`. No dashboard panel in v1.
- **R7 Honest report:** the shadow report states what overlap does and does not mean, and labels synthetic queries as synthetic (§5.7).
- **R8 Safe by construction:**
  - everything ZeroCache creates lives in a dedicated `zerocache` schema; it never creates objects in `public` and never alters user tables (until `finalize`);
  - the first run against a given database is `--dry-run` by default;
  - `finalize` always requires `--confirm <migration-id>`;
  - `plan` prints the exact `GRANT` statements for a least-privilege role;
  - nothing is dropped except by `finalize`.

### 4.3 Non-goals (v1)

Qdrant/Pinecone/Weaviate · chunking changes · Drift-Adapter bridging · multi-table migrations in one run · a dashboard panel · proxy aliases/shadow-embedding · cache integration in the CLI · providers beyond the existing adapters · hard quality gates.

### 4.4 Assumptions (not yet validated)

Postgres 14+, pgvector ≥ 0.7 (`halfvec`); single table per run; the corpus text lives in one text column; `finalize`'s fold-back mechanics need a design pass in M3 (least-specified step); `scan` pattern matching is accurate enough for a DM (revisit if the sweep shows heavy false positives).

---

## 5. Architecture

### 5.1 Crate layout

```text
zerocache-core / -ports / -adapters-*   (unchanged, reused)
zerocache-migrate     (NEW)  lib: state machine, pg access, scan, plan, backfill, catchup/watch, shadow, index, switch, finalize
                             bin: `zerocache migrate ...` (clap)
zerocache-http        (unchanged)
```

Dependency rule: `migrate → ports + adapters-*` (and `core` for canonicalization). `migrate` never depends on `http`. If cache support is ever added to the CLI, extract an engine then, not now.

### 5.2 Source hash

`src_hash = blake3(canonicalize_text(text))` using the existing `zerocache-core` function, so a hash match means "the text the new vector was made from is the text now in the row". This is the only coupling to existing code, and it is the catchup mechanism, not a cache key.

### 5.3 Postgres schema (all in schema `zerocache`)

```sql
create schema if not exists zerocache;

create table zerocache.migrations (
  id             bigserial primary key,
  table_name     text not null,
  id_column      text not null,
  text_column    text not null,
  old_column     text not null,
  old_model      text not null,
  new_model      text not null,
  new_dims       int  not null,
  new_type       text not null,            -- 'vector' | 'halfvec'
  state          text not null,            -- planned|expanded|verified|indexed|switched|finalized
  checkpoint_id  text,                     -- keyset cursor (text; cast in SQL)
  zerocache_ver  text not null,
  started_at     timestamptz not null default now(),
  updated_at     timestamptz not null default now()
);

-- one side table per migration; id type matches the user's id column
create table zerocache.docs_embedding_next (
  id        <id type>  primary key,
  embedding halfvec(3072) not null,        -- type/dims from config
  src_hash  bytea not null,
  model     text not null
);
```

The side table avoids `ALTER TABLE` on the user's hot table, avoids rewriting every row (bloat), and avoids row-lock contention with the app's own writes.

### 5.4 Dimension and index gotcha [Certain]

pgvector caps HNSW/IVFFlat indexes at 2,000 dims for `vector` and 4,000 for `halfvec` ([Supabase docs](https://supabase.com/docs/guides/ai/vector-indexes/hnsw-indexes)). A `vector(3072)` column ingests fine and then fails at `CREATE INDEX` ([particula.tech](https://particula.tech/blog/pgvector-2000-dimension-index-limit)), after the whole backfill. `plan` must reject `vector` > 2000 dims (suggest `halfvec` or a smaller `dimensions` parameter), reject `halfvec` > 4000, and match the existing index's operator class (`vector_cosine_ops` → `halfvec_cosine_ops`). Override only via `--accept`, and only for this warning, never for missing rows.

### 5.5 State machine (type-state)

```text
Planned → Expanded → Verified → Indexed → Switched → Finalized
                                    ▲          │
                                    └ rollback ┘
```

- `Expanded`: side table + state row exist; `backfill`, `catchup`, `watch` run here and repeat.
- `Verified`: reachable only when completeness holds and a shadow report exists.
- `Indexed`: HNSW built concurrently on the side table.
- `Switched`: the user has recorded that the app reads the new vectors.
- `Finalized`: reachable only from `Switched`, with explicit confirmation.

```rust
pub struct Planned; pub struct Expanded; pub struct Verified;
pub struct Indexed; pub struct Switched; pub struct Finalized;
pub struct Migration<S> { id: i64, spec: MigrationSpec, _s: PhantomData<S> }
// each transition consumes the previous state; the CLI rehydrates from the DB row via an `AnyMigration` enum
```

"Finalize before verify" is a compile error in library code; the CLI performs one runtime check on rehydration. This is the design decision worth a blog post.

### 5.6 Backfill, catchup, watch

**Backfill** (keyset pagination, never `OFFSET`):

```text
loop:
  rows = SELECT id, text FROM <table> t
         WHERE t.id > $checkpoint
           AND NOT EXISTS (SELECT 1 FROM zerocache.<side> s WHERE s.id = t.id)
         ORDER BY id LIMIT $batch
  if rows empty: break
  vectors = provider.embed_batch(new_model, texts)
  INSERT INTO zerocache.<side> ... SELECT * FROM UNNEST(...)   -- one statement
  UPDATE zerocache.migrations SET checkpoint_id = last_id      -- same transaction
  rate_limiter.until_ready(estimated_tokens).await
```

One transaction per page, checkpoint committed with the data. 429 → exponential backoff with jitter honoring `Retry-After` (`governor` token bucket [Likely]). Id column may be `bigint`, `uuid` or `text`: cursor kept as text.

**Catchup:** per page, `h_now = blake3(canonicalize(text))`; work needed when no side row exists or `src_hash != h_now`; embed only those; delete side rows whose source row no longer exists. `--until-stable` repeats until the delta per pass is below a threshold (default 0.1% of rows).

**Watch:** the same sweep on a poll interval (a trigger/`LISTEN` variant is v1.1) until `finalize`. New rows become searchable after at most one interval. This is what makes the app's write path irrelevant until `finalize`.

### 5.7 Shadow report

For each query: embed with old and new model, top-k against both columns, record overlap@k (secondary), rank shift of old top-1, and biggest movers.

**Quality via synthetic queries:** for each of N sampled chunks an LLM writes one question the chunk answers; the label is the chunk's id. This gives recall@k and nDCG@k for old and new with no human labels. Synthetic questions are easier than real ones, so the report labels them clearly. Real query logs are an optional input and replace the synthetic set when supplied.

Output: `shadow-report.md` + JSON. **Honesty rule (R7):** low overlap is not bad by itself; the report says so. Quality is **advisory**: a worse new model produces a plain warning and never blocks.

### 5.8 Gates, switch, finalize

**Hard gates (to `Verified` and `Indexed`), completeness only:** zero rows missing a new vector, zero `src_hash` mismatches, dim/type/operator-class checks passed.

**`index`:** `CREATE INDEX CONCURRENTLY` on the side table, with `lock_timeout` and retry/backoff; reports the long-running transactions it detects.

**`switch`:** ZeroCache changes nothing the app sees. The user deploys the app config change (model, table/column or join, dimension), then records it. `scan` supplies the checklist of sites. `rollback` is the app reverting that change plus a state record.

**`finalize`:** requires `--confirm <id>`, a quiet-period check that no row has an old-model vector without a current-hash new vector, and `scan` showing no remaining old-model write sites. It folds the side table into the main table (new typed column, copy, drop old) and removes the side table. Mechanics to be designed in M3.

### 5.9 `scan`

Pattern-based (ripgrep-style, not parsers), TS + Python + SQL, run on a repo or directory, read-only. Finds model strings, `vector(N)` / `halfvec(N)`, `match_*` functions and RPC calls, ORM column definitions (Drizzle, Prisma, SQLAlchemy, Supabase JS), index definitions and their operator classes. **Every finding carries a confidence label** (`certain` / `likely` / `verify`). Output: Markdown + JSON. Aggregate runs across many repos feed the public sweep study (§10).

---

## 6. Implementation plan

Each milestone ends with: green CI, a `decisions.md` entry, and one proof-of-work post (§10).

**Stop rule:** after the first 10 DMs (end of M1), if fewer than 2 reply with anything substantive, stop building M2 and reassess the target, the message or the pivot.

### M0 — Sweep, `scan` prototype, README hero (Week 1)

- [ ] Branch `pivot/migrate`; update `PRD.md` with §2/§4; add `MIGRATE.md`; `decisions.md` entry.
- [ ] **Target sweep:** YC open-source directory (147 companies) + GitHub code search for pgvector in dependencies/migrations. Output: a target list with evidence. If fewer than 10 repo-backed targets, widen to companies with public evidence of pgvector/Supabase (job posts, blog, docs).
- [ ] `scan` prototype (TS + Python + SQL patterns), run across the swept repos.
- [ ] README hero rewrite (§10.1). All `<placeholder>` numbers stay placeholders until a real run fills them.
- [ ] **Public post #1:** aggregate sweep study (no repo named publicly without maintainer agreement).

### M1 — `plan` + `start` + `backfill` (Weeks 2–3)

- [ ] `zerocache-migrate` crate: `clap`, `sqlx` (Postgres) + `pgvector` types [Likely].
- [ ] `plan`: rows, chars→tokens (chars/4 default), configurable price table, ETA, dim/index checks (§5.4), least-privilege `GRANT`s, Postgres/pgvector version checks. Needs a DB connection, so the user runs it locally.
- [ ] `start`, `backfill` (§5.6), R8 safety defaults.
- [ ] `testcontainers` + `pgvector/pgvector` image with a fake `EmbeddingProvider` that injects 429s and panics.
- [ ] **Acceptance:** kill the process at random points 20 times; final state identical to an uninterrupted run; the fake provider called exactly once per unique text.
- [ ] **First 10 DMs** (§10.3) using `scan` + parameterized estimate. Post #2: the `kill -9` clip, shipped only after the acceptance test passes.

### M2 — `catchup`, `watch`, `shadow`, gates, `index` (Weeks 4–5)

- [ ] Hash-diff `catchup --until-stable` and `watch`.
- [ ] `shadow` with synthetic queries, overlap@k, recall@k/nDCG@k, markdown + JSON.
- [ ] Completeness gates, `index` (`CONCURRENTLY`, `lock_timeout`).
- [ ] **Acceptance:** mutate 1% of rows during backfill; after `catchup --until-stable` zero missing, zero mismatches, and the provider was called only for mutated rows.
- [ ] Posts #3 (type-state) and #4 ("overlap is not quality").

### M3 — `switch`, `rollback`, `finalize`, proof runs (Weeks 6–7)

- [ ] `switch`, `rollback`, `finalize` (including fold-back design), `status --json`.
- [ ] **Load test:** a generator doing reads + writes against the live DB through the whole flow; zero failed requests.
- [ ] **Run 1:** OpenAI `text-embedding-3-small` → `3-large` on a public corpus you control (Rust Book or Postgres docs, ~50k chunks). This pair also triggers the 2,000-dim index trap, which `plan` must catch. Measure wall time, API calls, $, catchup cost after editing 1% of docs, shadow report.
- [ ] **Run 2:** a target's repo, same metrics, using the model pair they use today.
- [ ] Publish both under `demo/migration/`, fill the README numbers, post #5.

---

## 7. Testing strategy

| Layer | What | Tool |
|---|---|---|
| Unit | `src_hash`/canonicalize, state transitions, `scan` patterns | `cargo test` |
| Property | resume-after-crash equivalence; catchup idempotence | `proptest` |
| Integration | real Postgres + pgvector, fake provider with fault injection | `testcontainers` |
| Concurrency | writes against the source table during backfill, watch and finalize | `tokio` load generator |
| Fuzz | config parsing | `cargo-fuzz` |
| CI | `clippy -D warnings`, `fmt`, tests, MSRV pin | existing `ci.yml` |

---

## 8. Risks and open questions

| Risk | Mitigation |
|---|---|
| Too few YC targets with public pgvector repos | M0 sweep decides; widen to publicly-evidenced users; stop rule at M1. |
| `scan` false positives embarrass the DM | Confidence labels; measure on swept repos before any DM. |
| App's SQL/ORM breaks on a dimension/type change | `scan` lists every site; `plan` flags it; honest "assuming the app can accept the new dimension/type" promise. |
| Long-running transactions block `CREATE INDEX CONCURRENTLY` / finalize | `lock_timeout` + retry; report detected long transactions. |
| Table bloat | Side table avoids it until `finalize`; document `VACUUM` after fold-back. |
| `finalize` fold-back is under-specified | Design pass at the start of M3; keep the side table readable until it passes. |
| Overlap misread as quality | Report wording + synthetic-label metrics. |
| Fabricated or premature claims in README/posts | Placeholder rule; a claim ships only after its test passes. |
| Scope creep (Qdrant, GUI, Drift-Adapter, cache, aliases) | Nothing new until M3 numbers are published. |

Open questions: should `shadow` default to `vector` or `halfvec` when dims ≤ 2000 (measure in Run 1)? Trigger/`LISTEN` for `watch` (v1.1)?

---

## 9. Becoming a good Rust designer, using this project

**Read:** *Rust for Rustaceans* (Jon Gjengset); the Rust API Guidelines checklist (audit `zerocache-migrate` against it).

**Study** (1 hr/day, ask "why is it shaped like this?"): `ripgrep`, `axum`, `tokio::sync`, `sqlx`, `tantivy`, `redb`.

**Design skills this project exercises:** type-state APIs (§5.5); error design (`thiserror` in the lib, `anyhow` only in the CLI binary, no `unwrap()` on library paths); trait boundaries around the provider and database; async correctness (cancellation safety of backfill pages, no locks held across `.await`, bounded concurrency); ports & adapters you already have, now with a second consumer proving the boundary.

**Upstream PRs:** opportunistic only. If you hit a real bug in `sqlx` or `pgvector-rust` during M1–M3, fix it upstream and write it up. Not a scheduled deliverable.

**Litmus test:** a stranger uses `zerocache-migrate` as a library without reading docs, and misuse doesn't compile.

---

## 10. Go-to-market and proof of work

Public posts come **before** DMs, so anyone you message can click through and see a real body of work.

### 10.1 README hero

```markdown
<h1 align="center">ZeroCache</h1>
<h3 align="center">Switch embedding models without downtime.</h3>

<p align="center">
  Re-embed your pgvector corpus in the background · keep it in sync with live writes ·
  see a retrieval-quality report before you flip · roll back any time.
</p>

Your embedding model will be deprecated, or a better one will ship. Doing the move by hand
means a backlog that keeps changing while you re-embed it, a vector index that fails at
3,072 dimensions *after* you've paid for the whole backfill, and a cutover you can't undo.

ZeroCache makes it a resumable, rate-limited, reversible migration with the checks up front.

    $ zerocache migrate scan ./my-rag-app
      3 model references · 2 vector(1536) columns · 1 match_documents() RPC to update
      ! vector(3072) can't be HNSW-indexed (limit 2,000): use halfvec

    $ zerocache migrate plan
      <rows> rows · est. $<cost> · ~<eta> at <rpm> RPM
      ✖ caught before any spend: 3072-dim `vector` column would fail at CREATE INDEX

    $ zerocache migrate backfill     # kill it any time; rerun resumes; no page is billed twice
    $ zerocache migrate shadow       # recall@5 <old> → <new> (synthetic queries) · top-10 overlap <n>%
    $ zerocache migrate switch       # you flip one config value; rollback is a revert

old column keeps serving ──► side table fills ──► verify ──► switch ──► finalize
                                  ▲ live writes stay synced        ▲ undo until here

**Safe by construction:** lives in its own `zerocache` schema, never alters your tables,
dry-run first, drops nothing without `--confirm`, illegal step orders don't compile.

*Postgres + pgvector (incl. Supabase) · Rust · OpenAI, Gemini, Mistral · measured results in `demo/migration/`*
```

Rules: every `<placeholder>` stays until a real run fills it; the "kill it any time" line ships only after the M1 crash test passes; the hero visual is a recorded terminal demo (VHS or asciinema), not a screenshot.

### 10.2 Proof-of-work posts (LinkedIn long-form/carousels + X threads/clips, ~2–3 hrs/week)

| When | Post | Proof it carries |
|---|---|---|
| M0 | "I scanned N open-source RAG apps for embedding-migration hazards" (aggregate stats only) | original data, `scan` works |
| M1 | "Resumable backfills: I `kill -9`'d it 20 times" (clip) | the crash-resume test |
| M2 | "Making illegal migration states unrepresentable in Rust" | design judgment |
| M2 | "Overlap is not quality: what a shadow report can and can't tell you" | rigor |
| M3 | The two measured runs | numbers |

LinkedIn is where founders and hiring managers read; X is where Rust and infra people are. No repo is named in public without the maintainer's agreement.

### 10.3 Outreach (first batch at the end of M1)

**Find targets:** the M0 sweep list, filtered to **small, early-stage companies** (roughly under 25 people; large teams rarely hire cold). Working notes in `demo/migration/TARGETS.md`. **Timing:** job-hunting starts end of January 2027, so send the first DMs then; build M0–M2 and publish the public posts before that.

**First touch (no DB access, ever):** a `scan` report on their public repo + a parameterized estimate ("at 1M rows: ~$X, ~Y min; this index fails at 3072 dims unless `halfvec`") + a link to your public posts. **Second touch, for anyone who replies:** they run `plan` locally (nothing leaves their machine); the full proof run follows.

**Message template:**

> Hi <name>, I ran a read-only scan on <repo> to see what moving from <old model> to <new model> would involve: <N> places to change, one index trap (<detail>). Report attached, plus a cost estimate per million rows. I wrote up the approach here: <post link>. Built in Rust: <repo link>. Happy to run the full migration against a copy if useful.

Even a "no thanks" lands as a job application: you read their code, found a real future pain, and shipped measured results.

---

## 11. Master checklist

- [ ] M0 branch, PRD, MIGRATE.md, decisions entry; target sweep; `scan` prototype; README hero; post #1
- [ ] M1 plan/start/backfill + 20-kill crash test; first 10 DMs; stop-rule check; post #2
- [ ] M2 catchup/watch/shadow/gates/index + mutation-during-backfill test; posts #3–#4
- [ ] M3 switch/rollback/finalize + load test; two proof runs published; README numbers filled; post #5
- [ ] Opportunistic upstream PRs if real bugs surface
- [ ] Outreach to the remaining targets after M3

---

## 12. What changed from the first draft

| Was | Now | Why |
|---|---|---|
| Extract `zerocache-engine` (M1) | Skipped; `migrate` uses ports + adapters only | The CLI no longer needs the cached embed path |
| Cache as the checkpoint, key-compat invariant | Cache not used; Postgres checkpoint + `src_hash` | Cache is cold for the new model; coupling forced fragile `owner_id` alignment |
| Proxy shadow-embedding | Dropped | Can't tell doc from query embeds, so it pays for every live query; `catchup` covers it |
| Alias + column-rename cutover | Expand/contract; the app flips its own config | A rename can't fix the app's own type/dimension encoding |
| New column on the user's table | Side table in a `zerocache` schema | No ALTER, no row rewrite bloat, no lock contention |
| Cargo feature-gating of the gateway | README repositioning only | Risk and effort with no benefit to a DM reader |
| Dashboard panel / `/metrics` | `status` + `--json` | The CLI is a separate process from the proxy |
| States Planned→Backfilling→Shadowed→CutOver→Finalized | Planned→Expanded→Verified→Indexed→Switched→Finalized | Backfill/catchup are repeatable operations, not states |
| Outreach after M5 only | Public posts first; first DMs at end of M1 with `scan` | The goal is replies, and `scan` needs no data from the target |
| Quality gating undefined | Completeness hard-gated, quality advisory | Synthetic metrics are noisy; don't block or falsely reassure |
| Labels from real query logs | Synthetic queries with free labels | A stranger's repo has no query log |
| 6 weeks | ~7 weeks, with a stop rule | `scan` and the sweep were added |
