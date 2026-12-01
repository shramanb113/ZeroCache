# ZeroCache migrate

Switch embedding models in Postgres with pgvector without taking your app down. Full plan: `ZEROCACHE_PIVOT_GUIDE.md`.

## The idea

Your current column keeps serving traffic. ZeroCache fills a new table with vectors from the new model, keeps it in sync with live writes, shows you a side by side report, and builds the index. You change one setting in your app to switch. Until the final cleanup step, going back is just reverting that setting.

## Steps

| Step | What it does | Status |
|---|---|---|
| `scan` | Reads a repo and lists every place a model change will touch. Read only. | Works |
| `plan` | Cost, time, and problems like the 2,000 dimension index limit. | Not built |
| `start` | Creates a `zerocache` schema with a progress table and a side table. | Not built |
| `backfill` | Copies data to the new model. Safe to stop and restart. | Not built |
| `catchup` and `watch` | Picks up rows that changed while copying. | Not built |
| `shadow` | Compares old and new search results. | Not built |
| `index` | Builds the search index without blocking writes. | Not built |
| `switch` and `rollback` | Records the switch, or goes back. | Not built |
| `finalize` | Removes the old column. Needs `--confirm`. | Not built |

## Safety rules

- Everything ZeroCache creates lives in its own `zerocache` schema.
- Your tables stay untouched until `finalize`.
- The first run on a database is a dry run.
- Nothing is dropped unless you pass `--confirm`.
- A new model never gets a hard quality gate. Missing rows block the switch. Search quality is shown as advice only.

## Try the scan

```sh
cargo run -p zerocache-migrate -- migrate scan ./your-app
cargo run -p zerocache-migrate -- migrate scan ./your-app --format json
```

Findings are labelled `certain`, `likely` or `verify`. It matches patterns, not full code, so check the `verify` ones by hand.
