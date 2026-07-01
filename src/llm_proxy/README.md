# llm-proxy

A lightweight, OpenAI compatible reverse proxy (built with FastAPI) that serves as the **single caching and audit layer** for all LLM calls made by the Semantic Community Grouping pipeline (including extraction, embeddings, QA, and the scoring judge). This proxy is essential for reproducing the experiments described in the paper efficiently and without incurring duplicate API costs. Key features include:

- **Strips unsupported sampling params** (`temperature` by default) on `*/chat/completions`, so
  models that reject a hardcoded value still work.
- **Injects the real upstream API key**, so clients can point at the proxy with any key.
- **Caches** successful `chat/completions` and `embeddings` responses keyed on the request body —
  re-runs are free and reproducible.
- **Logs every request/response** to SQLite with full metadata: model, token usage, cost, latency,
  and cache hit/miss.
- **Forwards upstream `x-ratelimit-*` / `retry-after` headers** unchanged (our rate limiter reads them).

## Run

The proxy reads the project's single root `.env` (see `../../.env.example`), so set
`OPENAI_API_KEY` there once:

```bash
cp ../../.env.example ../../.env   # from repo root: cp .env.example .env — then set OPENAI_API_KEY
cd src/llm_proxy
docker compose up -d --build
curl -s localhost:8080/health
curl -s localhost:8080/stats     # per-model calls, tokens, cost, cache hits
```

The container reads `OPENAI_API_KEY` from the root `.env`. **After changing that key, run
`docker compose up -d` (or `restart`) so the container reloads it.**

## Point clients at it

The pipeline and scoring harness talk to the proxy through their OpenAI SDK clients. The same root
`.env` already sets the routing (`OPENAI_BASE_URL=http://localhost:8080/v1`); the proxy injects the
real key upstream, so clients may send any key.

## Cache + audit store

SQLite at `<PROXY_DATA_DIR>/llm_proxy.db` (default `src/llm_proxy/data/llm_proxy.db`), table `calls`
(one row per request, including cache hits). To reuse an existing cache — e.g. a previous run's
`data/` directory — set `PROXY_DATA_DIR` in the root `.env` and start with an explicit env-file so
compose can interpolate it: `docker compose --env-file ../../.env up -d`. Inspect cost/usage directly:

```bash
sqlite3 data/llm_proxy.db \
  "SELECT model, count(*), sum(total_tokens), sum(cost_usd), sum(cache_hit) FROM calls GROUP BY model;"
```

Responses carry `x-llm-proxy-cache: HIT|MISS`.

## Cost / pricing

`pricing.json` maps model → USD per 1K tokens (`input_per_1k`, `output_per_1k`). A model with
null/missing rates logs tokens with a **null cost**. Set `gpt-5.4-mini` rates there, then
`docker compose restart llm-proxy`. (`text-embedding-3-small` is pre-filled.)

## Config

All settings are environment variables (set in `.env` or the compose `environment:` block):

- `UPSTREAM_BASE_URL` (default `https://api.openai.com`)
- `STRIP_PARAMS` (default `temperature`) — comma-separated params removed from chat-completion bodies
- `CACHE_ENABLED` (default `1`)
- `PROXY_DATA_DIR` (default `./data`) — host directory mounted at `/data` for the cache + audit DB;
  point at an existing `data/` to reuse its cached responses
- `PROXY_DB` (default `/data/llm_proxy.db`) — DB path inside the container
- `PROXY_MAX_CONCURRENCY` (default `12`) — single global cap on concurrent upstream calls
- `PROXY_UPSTREAM_TIMEOUT` (default `180`) — fail a hung upstream call fast so the client retries
- `FLEX_MODELS` (default empty) — comma-separated models routed through OpenAI flex (~50% cheaper, queued)
- `PROXY_FLEX_TIMEOUT` (default `900`) — longer timeout for queued flex calls

## Limits

Non-streaming only. Our methods and Youtu both use non-streaming calls.
