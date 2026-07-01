from __future__ import annotations


def test_cluster_is_deterministic_across_runs(spark, tiny_corpus):
    def _stub_embed(texts, model):
        return [[float(ord(t[0]) % 2), float(len(t) % 7), 0.0] for t in texts]

    from scg.spark.config import SparkPipelineConfig
    from scg.spark.corpus import load_docs
    from scg.spark.stages import chunk, cluster, embed

    cfg = SparkPipelineConfig(
        corpus_root=tiny_corpus,
        out_root=tiny_corpus + "/o_det",
        max_community_tokens=5000,
    )
    blocks = chunk.run(spark, cfg, load_docs(spark, cfg))
    be = embed.run(spark, cfg, blocks, embed_fn=_stub_embed)

    def canonical(run_df):
        rows = run_df.collect()
        topics = {r.topic for r in rows}
        return {
            t: sorted([sorted(list(r.member_block_ids)) for r in rows if r.topic == t])
            for t in topics
        }

    run1 = canonical(cluster.run(spark, cfg, be))
    run2 = canonical(cluster.run(spark, cfg, be))
    assert run1 == run2


def test_cluster_enforces_max_and_no_floor(spark, tiny_corpus):
    def _stub_embed(texts, model):
        # cluster-friendly: two separable groups by first char bucket
        return [[float(ord(t[0]) % 2), float(len(t) % 7), 0.0] for t in texts]

    from scg.spark.config import SparkPipelineConfig
    from scg.spark.corpus import load_docs
    from scg.spark.stages import chunk, cluster, embed

    cfg = SparkPipelineConfig(
        corpus_root=tiny_corpus,
        out_root=tiny_corpus + "/o",
        max_community_tokens=5000,
    )
    blocks = chunk.run(spark, cfg, load_docs(spark, cfg))
    be = embed.run(spark, cfg, blocks, embed_fn=_stub_embed)
    comms = cluster.run(spark, cfg, be)
    assert set(comms.columns) == {
        "topic",
        "community_id",
        "member_block_ids",
        "member_texts",
        "n_tokens",
    }
    assert comms.count() >= 2  # at least one community per topic
    assert comms.filter("n_tokens > 5000").count() == 0
    # every block assigned to exactly one community within its topic (noise reassigned, none dropped)
    from pyspark.sql import functions as F

    exploded = comms.select("topic", F.explode("member_block_ids").alias("bid"))
    # total membership entries == #blocks proves each block appears exactly once (no drop, no dup);
    # the distinct check additionally rules out the same block landing in two communities.
    assert exploded.count() == blocks.count()
    assert exploded.distinct().count() == blocks.count()
