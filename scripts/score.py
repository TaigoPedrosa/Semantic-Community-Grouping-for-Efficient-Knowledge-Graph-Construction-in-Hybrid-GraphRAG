#!/usr/bin/env python
"""Score pipeline predictions against gold answers with the WildGraphBench judge.

Wraps scg.engine.eval.wildgraph.harness.run_eval, which invokes WildGraphBench's own
tools/eval.py (via its virtualenv) as a subprocess. Requires:
  - WildGraphBench checked out at benchmark/wildgraphbench/repo (or set WGB_DIR),
    with its own .venv and tools/eval.py present;
  - a reachable LLM proxy for the judge model (default http://localhost:8080/v1).

Usage:
  uv run python scripts/score.py --gold OUT/gold --pred OUT/predictions --outdir OUT/scores
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scg.engine.eval.wildgraph.harness import run_eval


def main() -> None:
    parser = argparse.ArgumentParser(prog="scg-score")
    parser.add_argument("--gold", required=True, type=Path, help="Directory of gold JSONL files")
    parser.add_argument("--pred", required=True, type=Path, help="Directory of prediction JSONL files")
    parser.add_argument("--outdir", required=True, type=Path, help="Where to write the score report")
    parser.add_argument("--model", default="gpt-5-mini", help="Judge model (default: gpt-5-mini)")
    parser.add_argument(
        "--base-url",
        default=None,
        help="LLM proxy base URL (default: http://localhost:8080/v1)",
    )
    args = parser.parse_args()

    report = run_eval(
        args.gold,
        args.pred,
        args.outdir,
        model=args.model,
        base_url=args.base_url,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
