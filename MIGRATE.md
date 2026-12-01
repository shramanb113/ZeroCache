# Switching AI models with ZeroCache

This tool helps you move your search data from one AI model to another without taking your app down. It's for Postgres with pgvector, Supabase included.

The full plan is in [ZEROCACHE_PIVOT_GUIDE.md](./ZEROCACHE_PIVOT_GUIDE.md). This page is the short version.

## How it works

Your current data keeps serving your app the whole time. ZeroCache builds a second copy using the new model, in its own separate area. It keeps that copy up to date while your data changes. It shows you old and new search results side by side. When you're happy, you change one setting in your app to point at the new copy. If something looks wrong, you change it back.

Only at the very end, when you're sure, does it clean up the old data. It asks you to confirm first.

## The steps

| Step | What it does | Status |
| --- | --- | --- |
| `scan` | Reads your code and lists everything a model change will touch. | Works |
| `plan` | Tells you the cost, the time, and any problems waiting for you. | Works |
| `start` | Sets up its own separate area in your database. | Works |
| `backfill` | Copies your data to the new model. Safe to stop and restart. | Works |
| `catchup` and `watch` | Picks up anything that changed while it was copying. | Not built yet |
| `shadow` | Compares old and new search results. | Not built yet |
| `index` | Builds the new search index without blocking your app. | Not built yet |
| `switch` and `rollback` | Records the switch, or goes back. | Not built yet |
| `finalize` | Removes the old data. Needs `--confirm`. | Not built yet |

## What a crash costs

If the program dies mid-copy, nothing is lost or doubled in your database, and the next run picks up where it stopped. The only waste is the one batch that was being paid for at that moment. Smaller batches mean a smaller loss. This is tested: the copy was interrupted 20 times and ended with exactly the same data as one clean run.

## The rules it follows

- Everything it creates lives in its own area. Your tables stay as they are until the final step.
- The first run on a database is a practice run.
- It deletes nothing unless you say so.
- Missing data stops the switch. Search quality is only shown as advice, because a score from sample questions can be noisy.

## Get the tool

The quickest way to run the scan needs nothing installed first:

```sh
npx zerocache-scan ./your-app
uvx zerocache-scan ./your-app
```

Both download the tool once and check it. To run any other step this way, start with `migrate`, like `npx zerocache-scan migrate plan --table docs ...`.

To scan every pull request, add the action to a workflow. It runs on Linux and macOS runners and comments when it finds something. Give the job `pull-requests: write` so it can comment.

```yaml
- uses: actions/checkout@v4
- uses: shramanb113/ZeroCache@v0.1.0
  with:
    path: .
```

Or download the archive for your system from the [latest release](https://github.com/shramanb113/ZeroCache/releases/latest) and unpack it. It holds a file called `zerocache`. On Linux and macOS, run `chmod +x zerocache` once. On Windows, use `.\zerocache.exe` wherever this page says `./zerocache`. Building it yourself works too: `cargo build --release -p zerocache-migrate` puts it in `target/release/zerocache`.

## Start and copy

Both commands are a practice run until you add `--yes`. Use the same table and model flags as `plan`.

```sh
export ZEROCACHE_DATABASE_URL=postgres://user:password@host:5432/db
export ZEROCACHE_API_KEY=your-embedding-provider-key

./zerocache migrate start    --table docs --text-column content --old-model text-embedding-3-small --new-model text-embedding-3-large --new-dims 3072 --yes
./zerocache migrate backfill --table docs --text-column content --old-model text-embedding-3-small --new-model text-embedding-3-large --new-dims 3072 --yes
```

You can stop `backfill` at any time and run it again. It skips rows that are done and picks up after the last saved point. Pick the provider with `--provider openai`, `gemini` or `mistral`.

It slows itself down to stay under your provider's limit. Set `--requests-per-minute` and `--tokens-per-minute` to match your plan. If the provider says "too many requests" or has a server error, it waits and tries again, up to 6 times, before it stops with an error. Run it again to continue.

## Try the plan

It only reads your database and changes nothing. Give it the table and the two models.

```sh
export ZEROCACHE_DATABASE_URL=postgres://user:password@host:5432/db
./zerocache migrate plan --table docs --text-column content --old-model text-embedding-3-small --new-model text-embedding-3-large --new-dims 3072
```

It tells you how many rows and tokens, a rough cost and time, what your index will need to become, and any problem that would stop you, like a model too big for your index. It also prints the exact permissions a limited role needs. The built-in prices are only a starting point, so pass `--price-per-million` with your own.

## Try the scan

```sh
./zerocache migrate scan ./your-app
./zerocache migrate scan ./your-app --format json
```

Each finding is marked `certain`, `likely` or `verify`. The scan looks for patterns in your files, so it can miss things or flag the wrong thing. Check the `verify` ones by hand.

## What it finds today

- Which AI models your code mentions.
- Your vector columns and how big they are.
- Your search functions and the code that calls them.
- Your search indexes.
- Problems you'd hit on a switch, like an index that can't handle a bigger model.
