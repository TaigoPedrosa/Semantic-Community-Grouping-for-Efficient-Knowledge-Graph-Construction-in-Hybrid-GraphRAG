from __future__ import annotations

from pyspark.sql import SparkSession

from scg.spark.config import SparkPipelineConfig
from scg.spark.parquetio import read_stage, stage_done, write_stage


def _maybe(spark: SparkSession, cfg: SparkPipelineConfig, name: str, compute):
    # Run compute() if stage not done (or overwrite); otherwise read cached Parquet.
    if stage_done(cfg, name) and not cfg.overwrite:
        return read_stage(spark, cfg, name)
    df = compute()
    write_stage(df, cfg, name)
    return read_stage(spark, cfg, name)


def run(
    spark: SparkSession,
    cfg: SparkPipelineConfig,
    *,
    stages: list[str] | None = None,
    stubs: dict | None = None,
) -> dict[str, str]:
    import warnings

    if stages is not None:
        warnings.warn(
            "pipeline.run ignores 'stages'; the full DAG runs and already-completed stages are "
            "cheap cached reads. To re-run a stage, delete its output dir or set overwrite=True.",
            stacklevel=2,
        )

    from scg.spark.corpus import load_docs, load_questions
    from scg.spark.parquetio import stage_path
    from scg.spark.stages import chunk, cluster, embed, export, extract, index, merge, ontology, qa

    s = stubs or {}
    embed_fn = s.get("embed_fn")
    induce_fn = s.get("induce_fn")
    extract_fn = s.get("extract_fn")
    answer_fn = s.get("answer_fn")

    result: dict[str, str] = {}

    # ── 1. docs (loaded fresh; also persisted for downstream typed reads) ──────────────────────
    docs_df = _maybe(spark, cfg, "docs", lambda: load_docs(spark, cfg))
    result["docs"] = stage_path(cfg, "docs")

    # ── 2. chunk ─────────────────────────────────────────────────────────────────────────────
    blocks_df = _maybe(spark, cfg, "blocks", lambda: chunk.run(spark, cfg, docs_df))
    result["blocks"] = stage_path(cfg, "blocks")

    # ── 3. embed ─────────────────────────────────────────────────────────────────────────────
    # Repartition off the topic-partitioned read (~12 parts) so mapInPandas runs llm_partitions
    # tasks → that many concurrent proxy calls (bounded by the master's slots + proxy cap).
    blocks_emb_df = _maybe(
        spark, cfg, "blocks_emb",
        lambda: embed.run(spark, cfg, blocks_df.repartition(cfg.llm_partitions), embed_fn=embed_fn),
    )
    result["blocks_emb"] = stage_path(cfg, "blocks_emb")

    # ── 4. ontology ──────────────────────────────────────────────────────────────────────────
    ontology_df = _maybe(
        spark, cfg, "ontology",
        lambda: ontology.run(spark, cfg, blocks_df, induce_fn=induce_fn),
    )
    result["ontology"] = stage_path(cfg, "ontology")

    # ── 5. cluster ───────────────────────────────────────────────────────────────────────────
    communities_df = _maybe(
        spark, cfg, "communities",
        lambda: cluster.run(spark, cfg, blocks_emb_df),
    )
    result["communities"] = stage_path(cfg, "communities")

    # ── 6. extract ───────────────────────────────────────────────────────────────────────────
    # Repartition the ~12k communities across llm_partitions so extraction (the dominant LLM cost)
    # runs that many concurrent one-shot calls instead of ~12 (one per topic Parquet partition).
    extractions_df = _maybe(
        spark, cfg, "extractions",
        lambda: extract.run(
            spark, cfg, communities_df.repartition(cfg.llm_partitions), ontology_df,
            extract_fn=extract_fn,
        ),
    )
    result["extractions"] = stage_path(cfg, "extractions")

    # ── 7. merge (dict → 3 stages) ───────────────────────────────────────────────────────────
    _merge_names = ("graph_entities", "graph_relationships", "graph_triples")
    _merge_keys = ("entities", "relationships", "triples")

    if all(stage_done(cfg, n) and not cfg.overwrite for n in _merge_names):
        graph = {k: read_stage(spark, cfg, n) for k, n in zip(_merge_keys, _merge_names)}
    else:
        graph_raw = merge.run(spark, cfg, extractions_df)
        graph = {}
        for key, name in zip(_merge_keys, _merge_names):
            write_stage(graph_raw[key], cfg, name)
            graph[key] = read_stage(spark, cfg, name)

    for key, name in zip(_merge_keys, _merge_names):
        result[name] = stage_path(cfg, name)

    # ── 8. index (dict → 2 stages) ───────────────────────────────────────────────────────────
    _index_names = ("entity_index", "chunk_index")

    if all(stage_done(cfg, n) and not cfg.overwrite for n in _index_names):
        idx = {k: read_stage(spark, cfg, k) for k in _index_names}
    else:
        idx_raw = index.run(spark, cfg, graph, blocks_emb_df, embed_fn=embed_fn)
        idx = {}
        for name in _index_names:
            write_stage(idx_raw[name], cfg, name)
            idx[name] = read_stage(spark, cfg, name)

    for name in _index_names:
        result[name] = stage_path(cfg, name)

    # ── 9. load questions (cheap, loaded fresh) ───────────────────────────────────────────────
    questions_df = load_questions(spark, cfg)

    # ── 10. qa ───────────────────────────────────────────────────────────────────────────────
    # Stage name "qa_out" avoids collision with export's {out_root}/predictions/{slug}/ JSONL dirs.
    predictions_df = _maybe(
        spark, cfg, "qa_out",
        lambda: qa.run(
            spark, cfg, questions_df,
            idx["entity_index"], idx["chunk_index"],
            embed_fn=embed_fn, answer_fn=answer_fn,
        ),
    )
    result["predictions"] = stage_path(cfg, "qa_out")

    # ── 11. export (terminal — writes JSONL files, not Parquet) ──────────────────────────────
    export_paths = export.run(cfg, predictions_df, questions_df)
    result.update(export_paths)

    return result
