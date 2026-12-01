# Changelog

## Unreleased

- Run the scan with no install: `npx zerocache-scan ./app` or `uvx zerocache-scan ./app`. Both fetch the release binary and check its checksum.
- A GitHub Action (`shramanb113/ZeroCache`) that scans pull requests and comments when it finds an embedding model or vector column.

## 0.1.0

First tagged release. MIT licensed.

### The proxy

- Caches embeddings and chat answers. Point your existing OpenAI-style client at it. No SDK.
- Works with OpenAI, Gemini, Mistral, HuggingFace, Azure, Bedrock and Vertex AI for embeddings, and with nine chat providers plus Anthropic `/v1/messages`.
- Streaming answers are saved and replayed. A paraphrased question can hit by meaning (opt-in build).
- Two or more replicas can share one Redis, and a repeated question is paid for once across all of them.
- Live savings page at `/dashboard` and Prometheus numbers at `/metrics`.
- Ask for a shorter vector with `dimensions`, or a smaller response with `encoding_format: base64`. Different sizes never share a cached answer.
- Optional protection: `ZEROCACHE_ADMIN_TOKEN` locks `/metrics` and `/dashboard`. `ZEROCACHE_MAX_TOKENS_PER_HOUR` stops one key from running up a bill.
- Errors tell you what happened: a rejected key is a 401, a rate limit is a 429, and the provider's own short reason is kept.

### The migrate tool

- `zerocache migrate scan` finds what a model change will touch in your code.
- `plan` estimates cost and time and catches problems, like a vector too big for an index, before you spend anything.
- `start` and `backfill` build the new vectors in their own area. Your tables are not touched. You can stop and resume at any time, and it stays under your provider's rate limit.

### Not built yet

- `catchup`, `shadow`, `index`, `switch`, `rollback` and `finalize`.
- Live tests against Anthropic, Bedrock, Vertex AI and Azure. They are tested with mock servers only.
