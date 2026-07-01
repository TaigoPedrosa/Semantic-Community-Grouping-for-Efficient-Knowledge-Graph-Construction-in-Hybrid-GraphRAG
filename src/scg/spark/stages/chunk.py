from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig


def run(spark: SparkSession, cfg: SparkPipelineConfig, docs_df: DataFrame) -> DataFrame:
    max_block_tokens = cfg.max_block_tokens

    def to_blocks(rows):
        from scg.engine.markdown_blocks import bound_chunks, markdown_to_chunks
        from scg.engine.tokens import TokenCounter
        counter = TokenCounter()
        for r in rows:
            chunks = bound_chunks(markdown_to_chunks(r.text, doc_id=r.doc_id), max_block_tokens)
            for c in chunks:
                yield (r.topic, c.doc_id, c.id, c.order, list(c.parent_path),
                       c.text, counter.count(c.text))

    rdd = docs_df.rdd.mapPartitions(to_blocks)
    return spark.createDataFrame(rdd, schema=schemas.BLOCKS)
