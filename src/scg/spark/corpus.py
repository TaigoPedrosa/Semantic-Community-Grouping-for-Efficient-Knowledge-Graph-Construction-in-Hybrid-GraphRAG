from __future__ import annotations

import json
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig


def discover_topics(corpus_root: str) -> list[tuple[str, str]]:
    root = Path(corpus_root) / "corpus"
    results: list[tuple[str, str]] = []
    for ref_dir in sorted(root.glob("*/*/reference_pages")):
        domain = ref_dir.parent.parent.name
        name = ref_dir.parent.name
        topic = f"{domain}/{name}"
        results.append((topic, str(ref_dir)))
    return results


def load_docs(spark: SparkSession, cfg: SparkPipelineConfig) -> DataFrame:
    rows: list[tuple[str, str, str]] = []
    for topic, ref_dir in discover_topics(cfg.corpus_root):
        for txt_path in sorted(Path(ref_dir).glob("*.txt")):
            doc_id = txt_path.stem
            text = txt_path.read_text(encoding="utf-8")
            rows.append((topic, doc_id, text))
    return spark.createDataFrame(rows, schema=schemas.DOCS)


def load_questions(spark: SparkSession, cfg: SparkPipelineConfig) -> DataFrame:
    topic_by_domain: dict[str, str] = {
        t.split("/")[0]: t for t, _ in discover_topics(cfg.corpus_root)
    }
    qa_root = Path(cfg.corpus_root) / "QA"
    rows: list[tuple[str, str, str, str, list[str], list[str]]] = []
    for jsonl_path in sorted(qa_root.glob("*/questions.jsonl")):
        domain = jsonl_path.parent.name
        if domain not in topic_by_domain:
            raise ValueError(f"QA domain {domain!r} has no corpus topic")
        topic = topic_by_domain[domain]
        with jsonl_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                qt_raw = r["question_type"]
                qt: str = qt_raw[0] if isinstance(qt_raw, list) else qt_raw
                rows.append((
                    topic,
                    r["question"],
                    qt,
                    r.get("answer") or "",
                    r.get("gold_statements") or [],
                    r.get("ref_urls") or [],
                ))
    return spark.createDataFrame(rows, schema=schemas.QUESTIONS)
