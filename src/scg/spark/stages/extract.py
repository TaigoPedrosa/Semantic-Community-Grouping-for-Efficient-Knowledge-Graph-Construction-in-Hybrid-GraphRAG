from __future__ import annotations

from collections.abc import Callable

import pandas as pd
from pyspark.sql import DataFrame, SparkSession

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig


def run(
    spark: SparkSession,
    cfg: SparkPipelineConfig,
    communities_df: DataFrame,
    ontology_df: DataFrame,
    *,
    extract_fn: Callable | None = None,
) -> DataFrame:
    # Collect the (tiny) ontology into a plain dict — cloudpickle-safe for worker closures.
    ontology_by_topic: dict = {}
    for row in ontology_df.collect():
        from scg.engine.types import Ontology

        ontology_by_topic[row.topic] = Ontology(
            entity_types=list(row.entity_types),
            relation_types=list(row.relation_types),
            attribute_types=list(row.attribute_types),
        )

    # Broadcast the ontology map so all workers share one copy.
    bc_ontology = spark.sparkContext.broadcast(ontology_by_topic)

    algorithm = cfg.algorithm
    _extract_fn = extract_fn

    def _apply(pdfs):
        from scg.engine.types import Chunk

        ontology_map = bc_ontology.value

        if _extract_fn is not None:
            _fn = _extract_fn
        else:
            from scg.engine.eval.wildgraph.construct import extract_community
            from scg.engine.extraction import UsageRecord
            from scg.spark.llm import proxy_client

            client = proxy_client(cfg, "extract")
            usage = UsageRecord(method="spark-M2")

            def _fn(members, ontology):
                return extract_community(
                    members, algorithm, ontology, client=client, usage=usage
                )

        for pdf in pdfs:
            rows = []
            for _, row in pdf.iterrows():
                topic = row["topic"]
                community_id = row["community_id"]
                member_texts = list(row["member_texts"])

                members = [
                    Chunk(id=f"{community_id}_m{i}", doc_id=topic, text=t, order=i)
                    for i, t in enumerate(member_texts)
                ]

                ontology = ontology_map.get(topic)
                result = _fn(members, ontology)
                rows.append({
                    "topic": topic,
                    "community_id": community_id,
                    "extraction_json": result.model_dump_json(),
                })

            yield pd.DataFrame(rows, columns=["topic", "community_id", "extraction_json"])

    return communities_df.mapInPandas(_apply, schema=schemas.EXTRACTIONS)
