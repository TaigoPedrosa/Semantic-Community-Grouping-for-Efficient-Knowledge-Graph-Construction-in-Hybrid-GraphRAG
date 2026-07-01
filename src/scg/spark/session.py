from __future__ import annotations

import os

from pyspark.sql import SparkSession

from scg.spark.config import SparkPipelineConfig
from scg.spark.paths import ensure_scg_on_path


def build_session(cfg: SparkPipelineConfig) -> SparkSession:
    ensure_scg_on_path()
    return (
        SparkSession.builder.master(cfg.master)
        .appName("spark-graphrag")
        .config("spark.sql.shuffle.partitions", cfg.shuffle_partitions)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.executorEnv.PYTHONPATH", os.environ.get("PYTHONPATH", ""))
        .getOrCreate()
    )
