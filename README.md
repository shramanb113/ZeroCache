<div align="center">

# ZeroCache

### Switch your AI model without breaking your app.
### And stop paying twice for the same answer.

[![CI](https://github.com/shramanb113/ZeroCache/actions/workflows/ci.yml/badge.svg)](https://github.com/shramanb113/ZeroCache/actions/workflows/ci.yml)
[![Docker Publish](https://github.com/shramanb113/ZeroCache/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/shramanb113/ZeroCache/actions/workflows/docker-publish.yml)
![Rust](https://img.shields.io/badge/built%20with-Rust-orange)
![Image](https://img.shields.io/badge/docker%20image-15%20MB-blue)

</div>

---

## The problem

AI models get retired. Better ones show up every few months. If your app searches your own data with AI, that data is stored as numbers made by one specific model. Change the model and every one of those numbers has to be made again. All of them.

Doing that by hand is slow and risky. Your data keeps changing while you copy it, something can fail at the very end after you've already paid for the whole job, and once you switch there's often no way back. Not fun.

## What ZeroCache does

Two tools, one project.

### 1. A safer way to switch models

You tell it what you're moving from and to. It does the move in small steps and checks the plan before it spends any money.

1. **Scan** your code and list everything the change will touch.
2. **Plan** the cost and the time, and catch problems early.
3. **Copy** your data to the new model in the background.
4. **Compare** old and new search results side by side.
5. **Switch** when you're ready. Go back if you need to.

It only works inside its own corner of your database. It never edits your tables, it starts with a practice run, and it won't delete anything unless you tell it to.

**Where this stands:** the scan works today. The other steps are being built, and I'll only post numbers once I've measured them.

Try the scan on any project. It only reads files and changes nothing. Pick whichever you already have:

```sh
npx zerocache-scan ./your-app
uvx zerocache-scan ./your-app
```

The first run downloads the tool and checks it. After that it starts instantly.

Here is what it prints for a small example app with a 1,536-number column and an HNSW index:

![Scan output showing two hazards for a model switch](assets/scan-example.png)

To check every pull request, add this to a workflow. It comments when a change touches an embedding model or a vector column:

```yaml
- uses: actions/checkout@v4
- uses: shramanb113/ZeroCache@v0.1.0
```

You can also grab the `zerocache` file from the [latest release](https://github.com/shramanb113/ZeroCache/releases/latest) and run `./zerocache migrate scan ./your-app`.

It works for Postgres with pgvector, Supabase included.

### 2. A cache that saves you money

Put ZeroCache between your app and the AI company. Ask the same question twice and you only pay once. The second answer comes back in under a millisecond for free.

This works today for chat, for Claude, and for embeddings. It helps most when you re-run tests, retry failed calls, or have a team of agents sending nearly the same prompts over and over.

There's a live page that shows how much it has saved you.

### How fast is it?

We measured a saved answer for a 3072-number vector on one laptop, with the proxy and the test script on the same machine:

| | One at a time | 16 at once | 64 at once |
| --- | --- | --- | --- |
| Answers per second | 1,420 | 5,190 | 4,324 |
| Typical wait | 0.7 ms | 2.6 ms | 8.6 ms |
| Slowest 1 in 100 | 1.2 ms | 8 ms | 31 ms |

With Redis shared between copies it's slower, about 2,800 per second, because every answer makes a trip to Redis. The test script is plain Python, so these numbers are a floor, not a ceiling. You can run it yourself: `demo/bench/hit-bench.py`.

Ask for `encoding_format: base64` and the same answer is 16 KB instead of 39 KB.

## Try it in two minutes

You need Docker. You don't need an API key to start it.

```sh
docker run -d --name zerocache -p 8080:8080 ghcr.io/shramanb113/zerocache:latest
curl http://localhost:8080/health
```

Then open `http://localhost:8080/dashboard` to watch your savings.

## Use it with the code you already have

There's nothing to install in your app. No new library, no plugin. You change one line, which is the address your app talks to. Your own key still goes with every request, and ZeroCache never stores it.

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/openai/v1",
    api_key="your-real-openai-key",
)
```

```ts
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://localhost:8080/openai/v1",
  apiKey: process.env.OPENAI_API_KEY,
});
```

Anything that can talk to OpenAI or Claude works the same way, in any language. It also works with Mistral, Gemini, Groq, DeepSeek and more.

## Built to be safe

- **Your key stays yours.** It's sent with each request and never saved.
- **People can't see each other's data.** Every user gets their own private cache.
- **A wrong answer is never saved.** Failed calls are passed through and forgotten.
- **Tiny and simple.** The Docker image is about 15 MB with nothing extra inside.
- **A spending brake, if you want one.** Set `ZEROCACHE_MAX_TOKENS_PER_HOUR` and one key can't run up your bill in a loop.
- **Lock the pages, if you want to.** Set `ZEROCACHE_ADMIN_TOKEN` and only people with it can see `/dashboard` and `/metrics`.

## What works and what doesn't yet

| | Status |
| --- | --- |
| Cache for chat, Claude and embeddings | Works |
| Live savings page | Works |
| Scan your code for model-switch problems | Works |
| Set up and copy your data to a new model | Works |
| Plan the cost, time and problems before you start | Works |
| Compare and switch | Being built |
| Python and TypeScript packages | Not planned. You don't need them |

## Read more

- [MIGRATE.md](./MIGRATE.md) explains the model-switch tool.
- [CACHE_REFERENCE.md](./CACHE_REFERENCE.md) has every setting and endpoint of the cache.
- [decisions.md](./decisions.md) is why things were built the way they were.
- [ZEROCACHE_PIVOT_GUIDE.md](./ZEROCACHE_PIVOT_GUIDE.md) is the full plan.

## License

MIT. See [LICENSE](./LICENSE). Use it, change it, ship it.
