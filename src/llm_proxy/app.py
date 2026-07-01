from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import time

import httpx
from fastapi import FastAPI, Request, Response

# OpenAI-compatible reverse proxy that is the single cache + audit layer for ALL
# LLM calls in this project (our extraction methods and the Youtu baseline). It:
#   - strips unsupported sampling params (`temperature`) on chat completions so
#     models like gpt-5.4-mini accept clients that hardcode one;
#   - injects the real upstream key (clients may send a dummy);
#   - caches successful chat/embeddings responses keyed on the request body, so
#     re-runs are free and reproducible;
#   - logs EVERY request/response to SQLite with full metadata (tokens, cost,
#     latency, cache hit/miss) for cost accounting and audit;
#   - forwards upstream `x-ratelimit-*` / `retry-after` headers unchanged.

UPSTREAM_BASE_URL = os.environ.get("UPSTREAM_BASE_URL", "https://api.openai.com").rstrip("/")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
STRIP_PARAMS = [p.strip() for p in os.environ.get("STRIP_PARAMS", "temperature").split(",") if p.strip()]
CACHE_ENABLED = os.environ.get("CACHE_ENABLED", "1") == "1"
DB_PATH = os.environ.get("PROXY_DB", "/data/llm_proxy.db")
PRICING_PATH = os.environ.get("PRICING_PATH", "/app/pricing.json")
CACHEABLE_ENDPOINTS = ("chat/completions", "embeddings")

# Single global cap on concurrent UPSTREAM calls, enforced here so EVERY client (our extraction,
# our QA/retrieval, the benchmark judge, the Youtu baseline) shares one budget -- no caller can
# pile connections onto the upstream and wedge it. Excess requests await the semaphore (queued,
# not dropped). The upstream timeout fails a hung call fast so the client's retry can recover,
# instead of holding a connection for the full default window.
MAX_CONCURRENCY = int(os.environ.get("PROXY_MAX_CONCURRENCY", "12"))
UPSTREAM_TIMEOUT = float(os.environ.get("PROXY_UPSTREAM_TIMEOUT", "180"))
_UPSTREAM_SEM = asyncio.Semaphore(MAX_CONCURRENCY)

# Models routed through OpenAI flex processing (service_tier="flex"): ~50% cheaper, but higher /
# queued latency and may 429 (resource_unavailable) under load -> the client SDK retries. Used for
# the gpt-5-mini judge. Flex calls get a longer upstream timeout since they can sit queued.
FLEX_MODELS = [m.strip() for m in os.environ.get("FLEX_MODELS", "").split(",") if m.strip()]
FLEX_UPSTREAM_TIMEOUT = float(os.environ.get("PROXY_FLEX_TIMEOUT", "900"))

_DROP_REQUEST_HEADERS = {"host", "content-length", "accept-encoding", "authorization"}
_DROP_RESPONSE_HEADERS = {"content-encoding", "content-length", "transfer-encoding", "connection"}


def _load_pricing() -> dict:
    try:
        with open(PRICING_PATH) as handle:
            raw = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    return {key: value for key, value in raw.items() if isinstance(value, dict)}


PRICING = _load_pricing()

_db_lock = threading.Lock()
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_conn.execute("PRAGMA journal_mode=WAL")
_conn.execute(
    """
    CREATE TABLE IF NOT EXISTS calls (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL, endpoint TEXT, model TEXT, request_hash TEXT,
        request_json TEXT, response_json TEXT, status INTEGER,
        prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER,
        cost_usd REAL, latency_ms REAL, cache_hit INTEGER
    )
    """
)
_conn.execute("CREATE INDEX IF NOT EXISTS idx_calls_hash ON calls(request_hash)")
try:
    _conn.execute("ALTER TABLE calls ADD COLUMN tag TEXT")  # per-run label from x-scg-run header
except sqlite3.OperationalError:
    pass  # already present
_conn.commit()

app = FastAPI(title="llm-proxy")


def _request_hash(path: str, body: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(path.encode())
    digest.update(b"\x00")
    digest.update(body)
    return digest.hexdigest()


def _cost(model: str | None, prompt_tokens: int, completion_tokens: int) -> float | None:
    price = PRICING.get(model or "")
    if not price:
        return None
    in_rate = price.get("input_per_1k")
    out_rate = price.get("output_per_1k")
    if not isinstance(in_rate, (int, float)) or not isinstance(out_rate, (int, float)):
        return None
    return round(in_rate * prompt_tokens / 1000 + out_rate * completion_tokens / 1000, 8)


def _usage_from(response_text: str) -> tuple[int, int, int]:
    try:
        usage = json.loads(response_text).get("usage") or {}
    except (json.JSONDecodeError, AttributeError):
        return (0, 0, 0)
    return (
        int(usage.get("prompt_tokens", 0) or 0),
        int(usage.get("completion_tokens", 0) or 0),
        int(usage.get("total_tokens", 0) or 0),
    )


def _log(row: dict) -> None:
    with _db_lock:
        _conn.execute(
            """
            INSERT INTO calls (ts, endpoint, model, tag, request_hash, request_json, response_json,
                               status, prompt_tokens, completion_tokens, total_tokens,
                               cost_usd, latency_ms, cache_hit)
            VALUES (:ts,:endpoint,:model,:tag,:request_hash,:request_json,:response_json,:status,
                    :prompt_tokens,:completion_tokens,:total_tokens,:cost_usd,:latency_ms,:cache_hit)
            """,
            row,
        )
        _conn.commit()


def _cache_lookup(request_hash: str) -> dict | None:
    with _db_lock:
        cursor = _conn.execute(
            "SELECT response_json, status, model, prompt_tokens, completion_tokens, total_tokens "
            "FROM calls WHERE request_hash=? AND cache_hit=0 AND status=200 ORDER BY id LIMIT 1",
            (request_hash,),
        )
        row = cursor.fetchone()
    if row is None:
        return None
    return {
        "response_json": row[0],
        "status": row[1],
        "model": row[2],
        "prompt_tokens": row[3],
        "completion_tokens": row[4],
        "total_tokens": row[5],
    }


@app.get("/health")
def health() -> dict:
    with _db_lock:
        logged = _conn.execute("SELECT count(*) FROM calls").fetchone()[0]
    return {
        "ok": True,
        "upstream": UPSTREAM_BASE_URL,
        "strip": STRIP_PARAMS,
        "key_set": bool(OPENAI_API_KEY),
        "cache_enabled": CACHE_ENABLED,
        "logged_calls": logged,
        "priced_models": sorted(PRICING),
    }


@app.get("/stats")
def stats() -> dict:
    cols = (
        "count(*), sum(prompt_tokens), sum(completion_tokens), sum(total_tokens), "
        "sum(cost_usd), sum(cache_hit)"
    )

    def shape(key: str, rows: list) -> list:
        return [
            {
                key: r[0],
                "calls": r[1],
                "prompt_tokens": r[2],
                "completion_tokens": r[3],
                "total_tokens": r[4],
                "cost_usd": round(r[5], 6) if r[5] is not None else None,
                "cache_hits": r[6],
            }
            for r in rows
        ]

    with _db_lock:
        by_run = _conn.execute(
            f"SELECT COALESCE(tag,'(untagged)'), {cols} FROM calls GROUP BY tag ORDER BY tag"
        ).fetchall()
        by_model = _conn.execute(f"SELECT model, {cols} FROM calls GROUP BY model ORDER BY model").fetchall()
    return {"by_run": shape("run", by_run), "by_model": shape("model", by_model)}


@app.api_route("/{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH"])
async def proxy(path: str, request: Request) -> Response:
    body = await request.body()
    endpoint = next((e for e in CACHEABLE_ENDPOINTS if e in path), path)
    tag = request.headers.get("x-scg-run")  # per-run label set by our clients; absent for Youtu
    model: str | None = None
    stream = False
    is_flex = False
    if body and any(e in path for e in CACHEABLE_ENDPOINTS):
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            model = payload.get("model")
            stream = bool(payload.get("stream"))
            if "chat/completions" in path:
                for param in STRIP_PARAMS:
                    payload.pop(param, None)
                if model is not None and any(model == fm or model.startswith(fm) for fm in FLEX_MODELS):
                    payload["service_tier"] = "flex"
                    is_flex = True
            body = json.dumps(payload).encode()

    cacheable = (
        CACHE_ENABLED
        and request.method == "POST"
        and not stream
        and any(e in path for e in CACHEABLE_ENDPOINTS)
    )
    request_hash = _request_hash(path, body) if cacheable else ""

    if cacheable:
        hit = _cache_lookup(request_hash)
        if hit is not None:
            _log(
                {
                    "ts": time.time(),
                    "endpoint": endpoint,
                    "model": hit["model"],
                    "tag": tag,
                    "request_hash": request_hash,
                    "request_json": body.decode("utf-8", "replace"),
                    "response_json": hit["response_json"],
                    "status": hit["status"],
                    "prompt_tokens": hit["prompt_tokens"],
                    "completion_tokens": hit["completion_tokens"],
                    "total_tokens": hit["total_tokens"],
                    "cost_usd": 0.0,
                    "latency_ms": 0.0,
                    "cache_hit": 1,
                }
            )
            return Response(
                content=hit["response_json"],
                status_code=hit["status"],
                headers={"content-type": "application/json", "x-llm-proxy-cache": "HIT"},
            )

    headers = {k: v for k, v in request.headers.items() if k.lower() not in _DROP_REQUEST_HEADERS}
    headers["authorization"] = f"Bearer {OPENAI_API_KEY}"
    start = time.perf_counter()
    try:
        async with _UPSTREAM_SEM:
            async with httpx.AsyncClient(timeout=FLEX_UPSTREAM_TIMEOUT if is_flex else UPSTREAM_TIMEOUT) as client:
                upstream = await client.request(
                    request.method,
                    f"{UPSTREAM_BASE_URL}/{path}",
                    content=body,
                    headers=headers,
                    params=request.query_params,
                )
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        # Surface as a retryable 503 so the client's rate-limiter retries instead of the call
        # hanging; do not cache failures.
        latency_ms = (time.perf_counter() - start) * 1000
        _log({
            "ts": time.time(), "endpoint": endpoint, "model": model, "tag": tag,
            "request_hash": "", "request_json": body.decode("utf-8", "replace"),
            "response_json": f'{{"error": "upstream {type(exc).__name__}"}}', "status": 503,
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0,
            "latency_ms": round(latency_ms, 2), "cache_hit": 0,
        })
        return Response(
            content=json.dumps({"error": {"message": f"upstream {type(exc).__name__}",
                                          "type": "upstream_timeout"}}).encode(),
            status_code=503, headers={"content-type": "application/json"},
        )
    latency_ms = (time.perf_counter() - start) * 1000
    response_text = upstream.text
    prompt_tokens, completion_tokens, total_tokens = _usage_from(response_text)

    _log(
        {
            "ts": time.time(),
            "endpoint": endpoint,
            "model": model,
            "tag": tag,
            "request_hash": request_hash,
            "request_json": body.decode("utf-8", "replace"),
            "response_json": response_text,
            "status": upstream.status_code,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": _cost(model, prompt_tokens, completion_tokens),
            "latency_ms": round(latency_ms, 2),
            "cache_hit": 0,
        }
    )

    response_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in _DROP_RESPONSE_HEADERS}
    response_headers["x-llm-proxy-cache"] = "MISS"
    return Response(content=upstream.content, status_code=upstream.status_code, headers=response_headers)
