#!/usr/bin/env bash
# run_local.sh — Run the Spark GraphRAG pipeline locally using the project venv.
#
# Zero-config demo (no args): runs the bundled example corpus and writes to runs/demo,
# installing deps and starting the LLM proxy automatically if needed:
#   ./scripts/run_local.sh
#
# Explicit run:
#   ./scripts/run_local.sh --corpus /path/to/corpus --out /path/to/output
#
# The only thing you must provide is a real OpenAI key, either way:
#   • inline:  OPENAI_API_KEY=sk-... ./scripts/run_local.sh
#   • in .env: cp .env.example .env  then set OPENAI_API_KEY
# The proxy injects it upstream, so all LLM calls are cached and cost-audited.
#
# The code lives in src/ as a single importable package, scg (scg.engine holds
# the KG-construction engine, scg.spark holds the Spark DAG). ensure_scg_on_path()
# (called by the pipeline at startup) adds src/ to sys.path and PYTHONPATH for both
# driver and worker processes, so no manual PYTHONPATH configuration is needed.
#
# Optional environment variables:
#   LLM_PROXY_URL          Base URL for the LLM proxy (default: http://localhost:8080/v1).
#   SPARK_MASTER           Spark master URL (default: local[*]).
#   WGB_DIR                Path to WildGraphBench repo (for scoring; default:
#                          benchmark/wildgraphbench/repo).
#   SKIP_PROXY_AUTOSTART=1 Do not auto-start the proxy; fail if it is unreachable.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# ── Default to the bundled demo when no corpus is given ──────────────────────
ARGS=("$@")
corpus_given=0
for a in "$@"; do case "$a" in --corpus|--corpus=*) corpus_given=1 ;; esac; done
if [[ ${corpus_given} -eq 0 ]]; then
    echo "[run_local] No --corpus given; running the bundled demo (examples/sample_corpus -> runs/demo)." >&2
    ARGS=(--corpus examples/sample_corpus --out runs/demo "${ARGS[@]}")
fi

# ── Config: require an OpenAI key from the shell env OR the project .env ─────
# The proxy and the pipeline each read the key from whichever source is present
# (shell env wins over .env). We only check that one exists so we fail early
# with a clear message instead of deep inside a failed LLM call.
have_key=0
if [[ -n "${OPENAI_API_KEY:-}" && "${OPENAI_API_KEY}" != "sk-..." ]]; then
    have_key=1
elif [[ -f .env ]] && grep -qE '^OPENAI_API_KEY=.+' .env && ! grep -qE '^OPENAI_API_KEY=sk-\.\.\.$' .env; then
    have_key=1
fi
if [[ ${have_key} -eq 0 ]]; then
    echo "[run_local] No OpenAI API key found. Provide it either way:" >&2
    echo "[run_local]   • inline:   OPENAI_API_KEY=sk-... ./scripts/run_local.sh" >&2
    echo "[run_local]   • in .env:  cp .env.example .env   then set OPENAI_API_KEY" >&2
    exit 1
fi

# ── Dependencies: create the venv on first run ──────────────────────────────
if [[ ! -x .venv/bin/python ]]; then
    echo "[run_local] No .venv found; installing dependencies with 'uv sync'." >&2
    uv sync
fi
export PYSPARK_PYTHON="${REPO_ROOT}/.venv/bin/python"
export PYSPARK_DRIVER_PYTHON="${REPO_ROOT}/.venv/bin/python"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# ── LLM proxy: start it automatically if it is not already healthy ───────────
PROXY_URL="${LLM_PROXY_URL:-http://localhost:8080/v1}"
HEALTH="${PROXY_URL%/v1}/health"
if ! curl -sf --max-time 3 "${HEALTH}" >/dev/null 2>&1; then
    if [[ "${SKIP_PROXY_AUTOSTART:-0}" == "1" ]]; then
        echo "[run_local] Proxy unreachable at ${HEALTH} and SKIP_PROXY_AUTOSTART=1; aborting." >&2
        exit 1
    fi
    if ! command -v docker >/dev/null 2>&1; then
        echo "[run_local] Proxy unreachable and docker not found." >&2
        echo "[run_local] Start it manually: cd src/llm_proxy && docker compose up -d" >&2
        exit 1
    fi
    echo "[run_local] LLM proxy not reachable at ${HEALTH}; starting it (docker compose up -d --build)..." >&2
    ( cd src/llm_proxy && docker compose up -d --build )
    printf '[run_local] Waiting for proxy health' >&2
    for _ in $(seq 1 60); do
        if curl -sf --max-time 3 "${HEALTH}" >/dev/null 2>&1; then printf ' — up.\n' >&2; break; fi
        printf '.' >&2; sleep 1
    done
    if ! curl -sf --max-time 3 "${HEALTH}" >/dev/null 2>&1; then
        printf '\n[run_local] Proxy did not become healthy in time; aborting.\n' >&2
        exit 1
    fi
fi

exec uv run python -m scg.spark.cli \
    --master "${SPARK_MASTER:-local[*]}" \
    "${ARGS[@]}"
