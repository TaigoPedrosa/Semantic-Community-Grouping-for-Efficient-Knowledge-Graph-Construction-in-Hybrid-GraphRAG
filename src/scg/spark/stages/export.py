from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from pyspark.sql import DataFrame

from scg.spark.config import SparkPipelineConfig


def _slug(topic: str) -> str:
    return topic.replace("/", "__")


def run(
    cfg: SparkPipelineConfig,
    predictions_df: DataFrame,
    questions_df: DataFrame,
) -> dict[str, str]:
    # {out_root}/predictions/{slug}/{mode}.jsonl and {out_root}/gold/{slug}.jsonl;
    # returned dict maps "predictions/{slug}/{mode}" and "gold/{slug}" -> path.
    from scg.engine.eval.wildgraph.predict import write_gold, write_predictions

    out_root = Path(cfg.out_root)
    written: dict[str, str] = {}

    # --- predictions ---
    pred_rows = predictions_df.collect()
    by_topic_mode: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in pred_rows:
        key = (row["topic"], row["retrieval_mode"])
        by_topic_mode[key].append({
            "question": row["question"],
            "answer": row["answer"],
            "question_type": row["question_type"],
        })

    for (topic, mode), records in by_topic_mode.items():
        slug = _slug(topic)
        dest = out_root / "predictions" / slug / f"{mode}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_predictions(records, dest)
        written[f"predictions/{slug}/{mode}"] = str(dest)

    # --- gold ---
    q_rows = questions_df.collect()
    by_topic_gold: dict[str, list[dict]] = defaultdict(list)
    for row in q_rows:
        qt = row["question_type"]
        if qt == "summary":
            gold_statements = list(row["gold_statements"] or [])
            gold_row: dict[str, object] = {
                "question": row["question"],
                "question_type": ["summary"],
                "gold_statements": gold_statements,
                "answer": " ".join(gold_statements),
            }
        else:
            gold_row = {
                "question": row["question"],
                "question_type": [qt],
                "answer": row["answer"],
            }
        by_topic_gold[row["topic"]].append(gold_row)

    for topic, gold_rows in by_topic_gold.items():
        slug = _slug(topic)
        dest = out_root / "gold" / f"{slug}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_gold(gold_rows, dest)
        written[f"gold/{slug}"] = str(dest)

    return written
