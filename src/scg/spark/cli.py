from __future__ import annotations

import argparse
import json
import sys


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="scg.spark.cli",
        description="Spark GraphRAG pipeline — ingest corpus, build KG, run QA, export predictions.",
    )
    p.add_argument("--corpus", required=True, help="Root directory of the corpus (contains corpus/ and QA/).")
    p.add_argument("--out", required=True, help="Root directory for pipeline outputs (Parquet + JSONL).")
    p.add_argument(
        "--topics",
        default=None,
        help="Comma-separated topic filter (best-effort; e.g. 'people/Alice,sci/Atoms').",
    )
    p.add_argument("--master", default="local[*]", help="Spark master URL (default: local[*]).")
    p.add_argument(
        "--stage",
        default=None,
        help="Run only up to this stage name (passed to pipeline.run as stages=[name]). "
             "Minimal support — the full DAG always runs; already-done stages are cheap no-ops.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Recompute all stages even if _SUCCESS markers exist.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    from dotenv import find_dotenv, load_dotenv

    from scg.spark.config import SparkPipelineConfig
    from scg.spark.paths import ensure_scg_on_path
    from scg.spark.pipeline import run
    from scg.spark.session import build_session

    load_dotenv(find_dotenv(usecwd=True))  # honor the project-root .env for the driver
    ensure_scg_on_path()

    cfg = SparkPipelineConfig(
        corpus_root=args.corpus,
        out_root=args.out,
        master=args.master,
        overwrite=args.overwrite,
    )

    # --topics: warn before the pipeline starts so the user can abort if surprised.
    if args.topics:
        requested = {t.strip() for t in args.topics.split(",")}
        print(f"[cli] --topics filter requested: {requested} (informational only; "
              "corpus discovery is filesystem-driven)", file=sys.stderr)

    spark = build_session(cfg)
    try:
        stages_filter = [args.stage] if args.stage else None
        result = run(spark, cfg, stages=stages_filter)

        print(json.dumps(result, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
