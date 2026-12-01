# Zerocache — launch video script

This file is the **spoken narration**, front to back — the words you read while
recording. The mechanics (what to type, what each stage looks like on screen,
recovery) are in [`RECORDING-RUNBOOK.md`](./RECORDING-RUNBOOK.md); the
second-screen teleprompter is `RECORDING-TELEPROMPTER.html`.

Read it in your own voice — it's written the way you'd actually say it, not the
way a press release reads. Light *(italic cues)* mark where you are in the demo;
don't read those.

### Numbers this script quotes

From the reference pass — `gpt-4.1` throughout, `text-embedding-3-small`,
one `--features semantic` instance (threshold 0.92), `--release` binary. **If
your own run comes out a little different, say your numbers — the words around
them don't change.**

| | run 1 (cold) | run 2 (warm) | run 3 (reworded) |
| --- | --- | --- | --- |
| upstream calls | 9 | 0 | 1 (a re-embedded query) |
| cost | ~$0.05 | $0.00 | $0.00 |
| wall time | ~31 s | 67 ms | ~3 s |
| `node --test` | 8 passed / 0 failed | 8 / 0, byte-identical | 8 / 0 |
| cache | — | 11 exact hits | 9 semantic hits (scores 0.93–1.00) |

> The coder decides how many test cases to write, so the pass count moves a
> little between runs — it's always `N passed / 0 failed`. The reviewer is on
> the OpenAI-wire fallback path unless you set an `ANTHROPIC_API_KEY` before
> recording (one spot below has an alternate line for that case).

---

## FULL SCRIPT  (~5 minutes of narration)

### 1 — Hook

*(black screen, one line: "Run it once. Every run after that is free." — then cut to the terminal, run 1 already typed)*

"Zerocache is a caching proxy for LLM calls. You host it yourself, you point your
existing OpenAI or Anthropic client at it with a one-line base-URL change, and
the second time you run any deterministic workload it's free — no SDK, no code
changes, and nothing leaves your infrastructure.

To show you what that's worth, I'm running a real workload through it: an
autonomous coding agent that takes a feature request, writes it across four
files, gets it reviewed, fixes what's flagged, and runs the tests — real API
calls, nothing faked. The agent is just the demo. The proxy is the product.
Watch what happens the second time it runs."

*(hit enter — the board renders, seven stages pending)*

### 2 — The problem

"First, why I built this.

If you ship anything with LLMs, you're paying for the same work over and over.
Your eval suite runs in CI a few hundred times a week — same prompts,
deterministic outputs, full price every time. You change one line of a prompt
and re-run the whole agent. Your multi-agent setup fans out near-identical
prompts across a dozen workers. A provider hiccups, your retry fires, and you
get billed for the whole call again. And every engineer on the team is
re-running the same flows locally all day long.

None of that is a rounding error. For a team doing serious agent work it's a
real line on the bill and a real drag on how fast you can move. The second time
you run a deterministic LLM workload, you shouldn't be paying for it again.
Today you are."

### 3 — Why today's tools don't close it

"You'd think this is solved. It isn't.

Provider-side prompt caching — OpenAI's automatic discount, Anthropic's
`cache_control` — only discounts the *input* tokens. The request still runs, you
still pay for every output token, and it expires in a few minutes. It does
nothing for a run you do tomorrow.

Framework caches, the ones built into LangChain or LlamaIndex, live inside one
process, only match byte-identical strings, and die when the process dies.

And the hosted semantic-cache services mean your prompts and your completions
leave your infrastructure and land in someone else's database. For most
enterprise deals, that's an instant no.

What nobody ships: a cache you host yourself, that works with any provider, does
both exact and fuzzy matching, and drops in with a one-line change and no SDK.
So I built it."

### 4 — What Zerocache is

"So, concretely, what it is. Zerocache is written in Rust and ships as one
static binary — about fourteen megabytes, built `FROM scratch`, no runtime, no
libc, no shell. The base-URL change is the whole integration; there's no
Zerocache SDK to install.

Every request carries your own provider key. Zerocache never holds a
credential — it just hashes your key so one caller's cache is never served to
another. It caches chat completions, Anthropic's messages API, and embeddings.
On the OpenAI-style chat endpoint it handles streaming too. And with one flag,
it'll match requests that mean the same thing even when they're not worded the
same. The agent demo you're watching exercises all of it."

### 5 — Run 1, cold

*(run 1 is progressing — narrate the stages as they light up)*

"Here's run one, live. Nothing is cached yet.

RETRIEVE — it chunks the sample repo and embeds it through Zerocache so the
planner has context.

PLAN — the architect writes an implementation plan.

BRIEF — and this is the first Zerocache feature you can see. Three coder workers
all ask for the same repo summary at the same instant. Same request, fired three
times at once. Zerocache collapses them into a single upstream call and hands
the one answer back to all three. Three to one, before the cache even has an
entry in it.

IMPLEMENT — the coders write the rate-limiter, wire it into the routes, add the
config knob, and write the tests. Four files.

REVIEW — the diff goes to a reviewer model, which reads it and writes up what it
wants changed. That review is a completion too, so it gets stored like
everything else.

*(alternate line — only if you set an Anthropic key before recording: "REVIEW — this goes to Claude, on its native messages API, not an OpenAI-shaped shim. Zerocache caches that surface natively.")*

FIX — the fixer takes that feedback and rewrites the files that were flagged.

VERIFY — `node --test`, in the actual work tree, for real."

*(the ledger settles)*

"So: nine upstream calls, about five cents, thirty seconds of real model work,
and the tests pass. The agent did the job. Now the reason for the whole demo."

### 6 — Run 2, warm: the second run is free

*(type run 2 with the --check flag, enter)*

"Same task. Same command. Nothing about the request changed. Watch the stage
markers."

*(every stage snaps to ⚡ almost instantly)*

"Every stage is a cache hit. The reviewer's write-up prints back instantly, from
the store. Zero upstream calls. Zero dollars. Sixty-seven milliseconds instead
of thirty seconds.

And the working tree it produced is byte-for-byte identical to run one — that's
what the `--check` flag verifies, and it fails the run if a single character is
off. `CHECK PASSED`, right there on screen.

That's what 'the second run is free' actually means. Your CI eval loop, your
prompt-tuning iteration, your re-run after a flaky test — the repeat is instant,
it costs nothing, and you can prove it's the same output. A provider's own
prompt cache can't do this: it still runs the call, and it still bills you for
the output."

### 7 — Run 3: reworded request, semantic near-match

"But real life isn't byte-identical. Someone rewrites the ticket. A teammate
asks for the same thing in their own words. Exact-match caching gives up here.
Zerocache doesn't have to."

*(show the two briefs side by side)*

"Same feature, two descriptions, not a sentence in common. One says 'add
per-API-key token-bucket rate limiting, sixty requests per minute.' The other
says 'clients are hammering the API, put a cap on how many requests each key can
make per minute, sixty.'

*(type run 3, enter — stages resolve to ⚡ with a semantic score)*

Different words, same intent — and nine of those calls are served straight from
run one's cache, matched by meaning. The score's on screen: around 0.93 to 1.0.

Here's the part that matters for trust. That similarity is computed by a small
embedding model running *inside* Zerocache. No extra API call. No second key.
Not one byte of your prompt leaves the box. It's gated by a deliberately
conservative threshold, so it errs toward a miss — toward doing the real
call — rather than toward a confident wrong answer. And what comes back is
always a real completion that was actually served before. Never a paraphrase,
never something generated to fill the gap.

This tier is opt-in — one build flag and one environment variable. The
exact-match cache you saw in runs one and two is on by default."

### 8 — The dashboard

*(switch to localhost:8080/dashboard)*

"And none of this is a black box. Zerocache serves a live dashboard — hit rate,
tokens you weren't billed for, dollars avoided, broken out per provider —
straight off the same metrics endpoint Prometheus scrapes.

*(nudge a price field, it recomputes live)*

The hit rate climbs as the repeats stack up, because that's exactly how this
gets used — you pay for the cold run once, and then CI runs it hundreds of
times. This is the number you put in front of whoever signs off on the infra
bill."

### 9 — Why it's safe to trust

"Two questions people always ask.

One: what happens when I upgrade the model? The model's identity is part of the
cache key — the provider, the model name, the adapter version, all of it. A new
model can't collide with the old entries. They just become unreachable. You
can't be handed a stale answer from a model you've stopped using.

Two: does it ever cache a failure? No. Only a successful, deterministic response
is stored. An error passes straight through with its real status code and is
forgotten. The cache is content-addressed — an entry is either correct or
absent, never wrong."

### 10 — Close

*(SAVINGS REPORT frozen on the left; repo + your handle on the right)*

"The coding agent was just how I showed it to you. The product is Zerocache: a
self-hosted caching proxy that makes every run after the first one free,
provable, and entirely yours — any provider, any framework, one base-URL
change. It's Rust, a single binary, open source, and bring-your-own-key.

Link's below. If you're building in this space, come talk to me."

*(fade to: "Run it once. Every run after that is free.")*

---

## SHORT CUT  (~90 seconds — one continuous read)

"Zerocache is a self-hosted caching proxy for LLM calls. One base-URL change,
your own key, and the second run of any deterministic workload is free.

Every AI team pays for the same work twice. CI eval loops, prompt iteration,
multi-agent fan-out, retry storms, local re-runs. Provider prompt caching only
discounts input tokens and expires in minutes. Framework caches die with the
process. Hosted caches take your prompts off your infrastructure.

To show it, I'm running a real workload through it — an autonomous coding agent
that ships a feature across four files, gets reviewed, and passes its tests, all
real API calls. Run one, cold: nine calls, about five cents, tests green. Watch
the BRIEF step — three identical concurrent calls collapsed into one.

Run two, same task: every stage a cache hit, output byte-for-byte identical,
zero dollars, sixty-seven milliseconds. The `--check` flag fails the run if it's
off by a character.

Run three, the same ticket reworded — no shared sentence. Nine calls still hit,
matched by a small embedding model running inside the proxy. Conservative
threshold, nothing leaves the box.

The agent's just the demo. Zerocache is the product — Rust, one binary, open
source, any provider. Link below."

---

## If you use B-roll — the two lines to say over it

**Scale / cross-replica:** "In-process coalescing is per process. Put Zerocache
behind a load balancer with three replicas and the same brand-new request could
still hit your provider once per replica. Turn on cross-replica coalescing on
the Redis backend and a single-key request is single-flighted across all of
them through a Redis lock — three pods, one upstream call, the other two wait
and read the fill."

**Partial invalidation:** "It's not record-and-replay. Change one line of the
task and re-run — only the calls downstream of that change re-bill. Everything
byte-identical to before still comes from cache. It's content-addressed, so it's
partial by construction."
