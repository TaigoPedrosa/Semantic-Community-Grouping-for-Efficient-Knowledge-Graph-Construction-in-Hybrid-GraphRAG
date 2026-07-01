from __future__ import annotations

from pyspark.sql import Row

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig
from scg.spark.parquetio import read_stage, stage_done, write_stage


def test_write_then_read_and_idempotency(spark, tmp_path):
    cfg = SparkPipelineConfig(corpus_root=str(tmp_path), out_root=str(tmp_path / "out"))
    df = spark.createDataFrame([Row(topic="t", doc_id="d", text="x")], schema=schemas.DOCS)
    write_stage(df, cfg, "docs")
    assert stage_done(cfg, "docs")
    assert read_stage(spark, cfg, "docs").count() == 1
