from __future__ import annotations

import numpy as np

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig


def run(spark, cfg: SparkPipelineConfig, blocks_emb_df):
    algorithm = cfg.algorithm
    max_tokens = cfg.max_community_tokens

    def cluster_topic(pdf):
        import pandas as pd
        from scg.engine.clustering.community import cluster_chunks
        from scg.engine.clustering.segment import segment_to_token_range

        topic = pdf["topic"].iloc[0]
        pdf = pdf.sort_values(["doc_id", "order", "block_id"], kind="stable")
        chunk_ids = pdf["block_id"].tolist()
        emb = np.asarray(pdf["embedding"].tolist(), dtype=np.float64)
        id_index = {cid: i for i, cid in enumerate(chunk_ids)}
        weights = dict(zip(pdf["block_id"], pdf["n_tokens"].astype(int)))
        text_by_id = dict(zip(pdf["block_id"], pdf["text"]))
        comms = segment_to_token_range(
            cluster_chunks(chunk_ids, emb, algorithm),
            emb,
            id_index,
            weights,
            algorithm,
            min_tokens=0,
            max_tokens=max_tokens,
        )
        out = []
        for c in comms:
            out.append({
                "topic": topic,
                "community_id": c.id,
                "member_block_ids": list(c.member_chunk_ids),
                "member_texts": [text_by_id[b] for b in c.member_chunk_ids],
                "n_tokens": int(sum(weights[b] for b in c.member_chunk_ids)),
            })
        return pd.DataFrame(
            out,
            columns=["topic", "community_id", "member_block_ids", "member_texts", "n_tokens"],
        )

    return blocks_emb_df.groupBy("topic").applyInPandas(cluster_topic, schema=schemas.COMMUNITIES)
