from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from pyspark.sql import DataFrame, SparkSession

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig

if TYPE_CHECKING:
    from scg.engine.types import ExtractionResult


def _merged_result(pdf: pd.DataFrame) -> ExtractionResult:
    from scg.engine.extraction.structured import (
        _merge_entities,
        _merge_relationships,
        _merge_triples,
    )
    from scg.engine.types import ExtractionResult

    pdf_sorted = pdf.sort_values("community_id", kind="stable")

    entities = []
    relationships = []
    triples = []
    for json_str in pdf_sorted["extraction_json"]:
        result = ExtractionResult.model_validate_json(json_str)
        entities = _merge_entities(entities, result.entities)
        relationships = _merge_relationships(relationships, result.relationships)
        triples = _merge_triples(triples, result.triples)

    return ExtractionResult(entities=entities, relationships=relationships, triples=triples)


def run(
    spark: SparkSession,
    cfg: SparkPipelineConfig,
    extractions_df: DataFrame,
) -> dict[str, DataFrame]:
    def _entities_apply(pdf: pd.DataFrame) -> pd.DataFrame:
        result = _merged_result(pdf)
        topic = pdf["topic"].iloc[0]
        rows = [
            {
                "topic": topic,
                "name": e.name,
                "type": e.type,
                "attributes": dict(e.attributes) if e.attributes else {},
            }
            for e in result.entities
        ]
        if not rows:
            rows = [{"topic": topic, "name": None, "type": None, "attributes": {}}]
        return pd.DataFrame(rows)

    def _relationships_apply(pdf: pd.DataFrame) -> pd.DataFrame:
        result = _merged_result(pdf)
        topic = pdf["topic"].iloc[0]
        rows = [
            {
                "topic": topic,
                "source": r.source,
                "relation": r.relation,
                "target": r.target,
                "description": r.description,
            }
            for r in result.relationships
        ]
        if not rows:
            rows = [{"topic": topic, "source": None, "relation": None, "target": None, "description": None}]
        return pd.DataFrame(rows)

    def _triples_apply(pdf: pd.DataFrame) -> pd.DataFrame:
        result = _merged_result(pdf)
        topic = pdf["topic"].iloc[0]
        rows = [
            {"topic": topic, "head": t.head, "relation": t.relation, "tail": t.tail}
            for t in result.triples
        ]
        if not rows:
            rows = [{"topic": topic, "head": None, "relation": None, "tail": None}]
        return pd.DataFrame(rows)

    df_e = (
        extractions_df.groupBy("topic")
        .applyInPandas(_entities_apply, schema=schemas.ENTITIES)
    )
    df_r = (
        extractions_df.groupBy("topic")
        .applyInPandas(_relationships_apply, schema=schemas.RELATIONSHIPS)
    )
    df_t = (
        extractions_df.groupBy("topic")
        .applyInPandas(_triples_apply, schema=schemas.TRIPLES)
    )

    return {"entities": df_e, "relationships": df_r, "triples": df_t}
