from __future__ import annotations

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from scg.spark import schemas
from scg.spark.config import SparkPipelineConfig


def run(
    spark: SparkSession,
    cfg: SparkPipelineConfig,
    questions_df: DataFrame,
    entity_index_df: DataFrame,
    chunk_index_df: DataFrame,
    *,
    embed_fn=None,
    answer_fn=None,
) -> DataFrame:
    algorithm = cfg.algorithm
    modes = cfg.retrieval_modes
    k_fact = cfg.top_k_fact
    k_summary = cfg.top_k_summary

    # Union the two indices into a single (topic, kind, text, embedding) DF.
    # entity_index: kind="graph"; chunk_index: kind="flat" (drop block_id).
    graph_df = (
        entity_index_df
        .select("topic", "text", "embedding")
        .withColumn("kind", F.lit("graph"))
        .select("topic", "kind", "text", "embedding")
    )
    flat_df = (
        chunk_index_df
        .select("topic", "text", "embedding")
        .withColumn("kind", F.lit("flat"))
        .select("topic", "kind", "text", "embedding")
    )
    index_df = graph_df.union(flat_df)

    # Capture closed-over variables for the UDF
    _embed_fn = embed_fn
    _answer_fn = answer_fn
    _cfg = cfg
    _algorithm = algorithm
    _modes = modes
    _k_fact = k_fact
    _k_summary = k_summary

    def _qa(q_pdf: pd.DataFrame, idx_pdf: pd.DataFrame) -> pd.DataFrame:
        from scg.engine.eval.retrieve import _top_k  # noqa: PLC2701

        # Resolve effective embed/answer functions once per partition.
        # If both stubs are supplied (test path), use them directly — no client built.
        # Otherwise build a single proxy client for this partition and close over it.
        if _embed_fn is not None and _answer_fn is not None:
            eff_embed = _embed_fn
            eff_answer = _answer_fn
        else:
            from scg.engine.eval import generate
            from scg.spark.llm import proxy_client

            client = proxy_client(_cfg, "qa")

            def eff_embed(texts: list[str], model: str) -> list[list[float]]:
                return [d.embedding for d in client.embeddings.create(model=model, input=texts).data]

            def eff_answer(question: str, contexts: list[str]) -> str:
                return generate.answer(question, contexts, client=client, model=_cfg.qa_model)

        # Build graph matrix+texts and flat matrix+texts from the index partition.
        graph_sub = idx_pdf[idx_pdf["kind"] == "graph"]
        flat_sub = idx_pdf[idx_pdf["kind"] == "flat"]

        graph_texts: list[str] = graph_sub["text"].tolist()
        flat_texts: list[str] = flat_sub["text"].tolist()

        graph_matrix = (
            np.asarray(graph_sub["embedding"].tolist(), dtype="float32")
            if len(graph_texts) > 0
            else np.zeros((0, 1), dtype="float32")
        )
        flat_matrix = (
            np.asarray(flat_sub["embedding"].tolist(), dtype="float32")
            if len(flat_texts) > 0
            else np.zeros((0, 1), dtype="float32")
        )

        rows: list[dict[str, str]] = []
        for _, qrow in q_pdf.iterrows():
            topic: str = qrow["topic"]
            question: str = qrow["question"]
            question_type: str = qrow["question_type"]

            k = _k_summary if question_type == "summary" else _k_fact

            # Embed the query using the same stub/fn as was used to build the index.
            qvec = np.asarray(eff_embed([question], _algorithm.embedding_model)[0], dtype="float32")

            flat_hits = _top_k(qvec, flat_matrix, flat_texts, k)
            graph_hits = _top_k(qvec, graph_matrix, graph_texts, k)
            hybrid_hits = list(dict.fromkeys(graph_hits + flat_hits))

            hits_by_mode: dict[str, list[str]] = {
                "flat": flat_hits,
                "graph": graph_hits,
                "hybrid": hybrid_hits,
            }

            for mode in _modes:
                contexts = hits_by_mode.get(mode, [])
                ans = eff_answer(question, contexts)
                rows.append({
                    "topic": topic,
                    "question": question,
                    "question_type": question_type,
                    "retrieval_mode": mode,
                    "answer": ans,
                })

        return pd.DataFrame(rows, columns=["topic", "question", "question_type", "retrieval_mode", "answer"])

    predictions = (
        questions_df
        .groupby("topic")
        .cogroup(index_df.groupby("topic"))
        .applyInPandas(_qa, schema=schemas.PREDICTIONS)
    )
    return predictions
