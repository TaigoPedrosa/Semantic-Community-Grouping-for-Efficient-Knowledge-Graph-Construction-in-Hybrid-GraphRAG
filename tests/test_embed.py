from __future__ import annotations


def test_embed_attaches_vectors(spark, tiny_corpus):
    def _stub_embed(texts, model):
        # deterministic 8-dim vectors from text length + first char
        return [[float(len(t)), float(ord(t[0]) if t else 0)] + [0.0] * 6 for t in texts]

    from scg.spark.config import SparkPipelineConfig
    from scg.spark.corpus import load_docs
    from scg.spark.stages import chunk, embed
    cfg = SparkPipelineConfig(corpus_root=tiny_corpus, out_root=tiny_corpus + "/o")
    blocks = chunk.run(spark, cfg, load_docs(spark, cfg))
    out = embed.run(spark, cfg, blocks, embed_fn=_stub_embed)
    assert "embedding" in out.columns
    row = out.first()
    assert len(row.embedding) == 8
    assert out.count() == blocks.count()
