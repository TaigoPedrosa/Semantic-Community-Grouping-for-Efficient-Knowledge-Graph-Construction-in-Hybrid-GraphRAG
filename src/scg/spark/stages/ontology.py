from __future__ import annotations

from collections.abc import Callable

import pandas as pd
from pyspark.sql import DataFrame, SparkSession

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig


def run(
    spark: SparkSession,
    cfg: SparkPipelineConfig,
    blocks_df: DataFrame,
    *,
    induce_fn: Callable | None = None,
) -> DataFrame:
    algorithm = cfg.algorithm
    _induce_fn = induce_fn

    def _apply(pdf: pd.DataFrame) -> pd.DataFrame:
        from scg.engine.types import Chunk

        topic = pdf["topic"].iloc[0]
        sample = pdf.sort_values("order").head(10)
        chunks = [
            Chunk(
                id=str(row.block_id),
                doc_id=str(row.doc_id),
                text=str(row.text),
                order=int(row.order),
                parent_path=list(row.parent_path),
            )
            for row in sample.itertuples()
        ]

        if _induce_fn is not None:
            ontology = _induce_fn(chunks)
        else:
            from scg.engine.extraction import UsageRecord, induce_schema

            from scg.spark.llm import proxy_client

            ontology = induce_schema(
                chunks,
                algorithm,
                client=proxy_client(cfg, "schema"),
                usage=UsageRecord(method="schema"),
            )

        return pd.DataFrame([{
            "topic": topic,
            "entity_types": ontology.entity_types,
            "relation_types": ontology.relation_types,
            "attribute_types": ontology.attribute_types,
        }])

    return blocks_df.groupBy("topic").applyInPandas(_apply, schema=schemas.ONTOLOGY)
