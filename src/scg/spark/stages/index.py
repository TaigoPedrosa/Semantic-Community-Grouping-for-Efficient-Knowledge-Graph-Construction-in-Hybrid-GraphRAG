from __future__ import annotations

import pandas as pd
from pyspark.sql import DataFrame, SparkSession

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig


def run(
    spark: SparkSession,
    cfg: SparkPipelineConfig,
    graph: dict[str, DataFrame],
    blocks_emb_df: DataFrame,
    *,
    embed_fn=None,
) -> dict[str, DataFrame]:
    # chunk_index: reuse block embeddings directly — no re-embedding
    chunk_index = blocks_emb_df.select("topic", "block_id", "text", "embedding")

    # Build (topic, text) rows for the entity index from the three graph tables.
    # Formatting must match scg.engine.eval.retrieve.index_texts exactly:
    #   entity:       "{name} ({type})" + optional " — k=v; k=v"
    #   relationship: "{source} {relation} {target}"
    #   triple:       "{head} {relation} {tail}"

    entities_df = graph["entities"]
    relationships_df = graph["relationships"]
    triples_df = graph["triples"]

    algorithm = cfg.algorithm

    def _entity_texts(pdfs):
        for pdf in pdfs:
            rows = []
            for _, row in pdf.iterrows():
                topic = row["topic"]
                name = row["name"]
                typ = row["type"]
                attrs = row["attributes"]
                if name is None:
                    continue
                attrs_str = "; ".join(f"{k}={v}" for k, v in (attrs or {}).items())
                suffix = f" — {attrs_str}" if attrs_str else ""
                text = f"{name} ({typ}){suffix}"
                rows.append({"topic": topic, "text": text})
            yield pd.DataFrame(rows, columns=["topic", "text"])

    def _relationship_texts(pdfs):
        for pdf in pdfs:
            rows = []
            for _, row in pdf.iterrows():
                topic = row["topic"]
                source = row["source"]
                relation = row["relation"]
                target = row["target"]
                if source is None:
                    continue
                text = f"{source} {relation} {target}"
                rows.append({"topic": topic, "text": text})
            yield pd.DataFrame(rows, columns=["topic", "text"])

    def _triple_texts(pdfs):
        for pdf in pdfs:
            rows = []
            for _, row in pdf.iterrows():
                topic = row["topic"]
                head = row["head"]
                relation = row["relation"]
                tail = row["tail"]
                if head is None:
                    continue
                text = f"{head} {relation} {tail}"
                rows.append({"topic": topic, "text": text})
            yield pd.DataFrame(rows, columns=["topic", "text"])

    _text_schema = "topic string, text string"

    entity_texts = entities_df.mapInPandas(_entity_texts, schema=_text_schema)
    rel_texts = relationships_df.mapInPandas(_relationship_texts, schema=_text_schema)
    triple_texts = triples_df.mapInPandas(_triple_texts, schema=_text_schema)

    combined_texts = entity_texts.union(rel_texts).union(triple_texts)

    # Embed the text strings using the same mapInPandas + embed_chunks pattern as embed.py
    def _embed_texts(pdfs):
        from scg.engine.clustering.embed import embed_chunks
        from scg.engine.types import Chunk

        eff_embed = embed_fn
        if eff_embed is None:
            from scg.spark.llm import proxy_client
            _client = proxy_client(cfg, "index")
            def eff_embed(texts, model):
                return [d.embedding for d in _client.embeddings.create(model=model, input=texts).data]

        for pdf in pdfs:
            if pdf.empty:
                yield pd.DataFrame(columns=["topic", "text", "embedding"])
                continue
            chunks = [
                Chunk(id=f"idx_{i}", doc_id=row["topic"], text=row["text"], order=i)
                for i, (_, row) in enumerate(pdf.iterrows())
            ]
            _ids, matrix = embed_chunks(chunks, algorithm, embed_fn=eff_embed)
            out = pdf[["topic", "text"]].copy()
            out["embedding"] = [list(map(float, v)) for v in matrix]
            yield out

    entity_index = combined_texts.mapInPandas(_embed_texts, schema=schemas.ENTITY_INDEX)

    return {"entity_index": entity_index, "chunk_index": chunk_index}
