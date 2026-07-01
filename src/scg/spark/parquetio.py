from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from scg.spark.config import SparkPipelineConfig


def stage_path(cfg: SparkPipelineConfig, name: str) -> str:
    return str(Path(cfg.out_root) / name)


def stage_done(cfg: SparkPipelineConfig, name: str) -> bool:
    return (Path(stage_path(cfg, name)) / "_SUCCESS").exists()


def write_stage(df: DataFrame, cfg: SparkPipelineConfig, name: str) -> str:
    path = stage_path(cfg, name)
    df.write.mode("overwrite").partitionBy("topic").parquet(path)
    return path


def read_stage(spark: SparkSession, cfg: SparkPipelineConfig, name: str) -> DataFrame:
    return spark.read.parquet(stage_path(cfg, name))
