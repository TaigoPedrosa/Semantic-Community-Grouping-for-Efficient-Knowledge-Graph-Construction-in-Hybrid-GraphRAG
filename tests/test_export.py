from __future__ import annotations

import json
from pathlib import Path

import pytest

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig
from scg.spark.stages import export


@pytest.fixture()
def cfg(tmp_path) -> SparkPipelineConfig:
    return SparkPipelineConfig(
        corpus_root=str(tmp_path / "corpus"),
        out_root=str(tmp_path / "out"),
    )


@pytest.fixture()
def predictions_df(spark):
    rows = [
        ("people/Alice", "Who is Alice?", "single-fact", "hybrid", "Alice is a researcher."),
        ("people/Alice", "Who is Alice?", "single-fact", "flat", "Alice is a researcher."),
        ("people/Alice", "Summarize Alice.", "summary", "hybrid", "Alice founded a lab."),
    ]
    return spark.createDataFrame(rows, schema=schemas.PREDICTIONS)


@pytest.fixture()
def questions_df(spark):
    rows = [
        (
            "people/Alice",
            "Who is Alice?",
            "single-fact",
            "Alice is a researcher.",
            ["Alice is a researcher."],
            [],
        ),
        (
            "people/Alice",
            "Summarize Alice.",
            "summary",
            "Alice founded a lab.",
            ["Alice founded a lab.", "She secured funding."],
            [],
        ),
    ]
    return spark.createDataFrame(rows, schema=schemas.QUESTIONS)


def test_export_writes_predictions_jsonl(spark, cfg, predictions_df, questions_df):
    out = export.run(cfg, predictions_df, questions_df)

    p = Path(cfg.out_root) / "predictions" / "people__Alice" / "hybrid.jsonl"
    assert p.exists(), f"Expected {p} to exist"
    lines = p.read_text(encoding="utf-8").splitlines()
    assert lines, "Expected at least one line in predictions jsonl"
    line = json.loads(lines[0])
    # write_predictions emits 'pred_answer' (not 'answer') — matches WildGraphBench scorer schema
    assert {"question", "pred_answer", "question_type"} <= set(line), f"Missing keys in {line}"

    assert "predictions/people__Alice/hybrid" in out
    assert "predictions/people__Alice/flat" in out


def test_export_writes_gold_jsonl(spark, cfg, predictions_df, questions_df):
    out = export.run(cfg, predictions_df, questions_df)

    g = Path(cfg.out_root) / "gold" / "people__Alice.jsonl"
    assert g.exists(), f"Expected {g} to exist"
    lines = g.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2, f"Expected 2 gold lines, got {len(lines)}"

    parsed = [json.loads(line) for line in lines]
    summary_line = next(row for row in parsed if row.get("question_type") == ["summary"])
    assert "gold_statements" in summary_line
    assert summary_line["answer"] == "Alice founded a lab. She secured funding."

    fact_line = next(row for row in parsed if row.get("question_type") == ["single-fact"])
    assert fact_line["answer"] == "Alice is a researcher."

    assert "gold/people__Alice" in out


def test_export_slug_replaces_slash(spark, cfg, predictions_df, questions_df):
    out = export.run(cfg, predictions_df, questions_df)
    # Topic 'people/Alice' → slug 'people__Alice'
    assert any("people__Alice" in k for k in out)
    # No raw slash in artifact keys (filesystem paths)
    for path_str in out.values():
        assert "people/Alice" not in path_str
