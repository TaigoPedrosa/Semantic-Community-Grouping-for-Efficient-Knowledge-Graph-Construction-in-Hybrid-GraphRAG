from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig


def run(spark: SparkSession, cfg: SparkPipelineConfig, blocks_df: DataFrame, *, embed_fn=None) -> DataFrame:
    algorithm = cfg.algorithm

    def embed_part(pdfs):
        from scg.engine.clustering.embed import embed_chunks
        from scg.engine.types import Chunk

        eff_embed = embed_fn
        if eff_embed is None:
            from scg.spark.llm import proxy_client
            _client = proxy_client(cfg, "embed")
            def eff_embed(texts, model):
                return [d.embedding for d in _client.embeddings.create(model=model, input=texts).data]

        for pdf in pdfs:
            chunks = [Chunk(id=r.block_id, doc_id=r.doc_id, text=r.text, order=int(r.order),
                            parent_path=list(r.parent_path)) for r in pdf.itertuples()]
            _ids, matrix = embed_chunks(chunks, algorithm, embed_fn=eff_embed)
            pdf = pdf.copy()
            pdf["embedding"] = [list(map(float, v)) for v in matrix]
            yield pdf

    return blocks_df.mapInPandas(embed_part, schema=schemas.BLOCKS_EMB)
