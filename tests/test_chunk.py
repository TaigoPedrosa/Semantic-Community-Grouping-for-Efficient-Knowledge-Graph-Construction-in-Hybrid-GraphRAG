from __future__ import annotations


def test_chunk_produces_blocks_with_schema(spark, tiny_corpus):
    from scg.spark.config import SparkPipelineConfig
    from scg.spark.corpus import load_docs
    from scg.spark.stages import chunk
    cfg = SparkPipelineConfig(corpus_root=tiny_corpus, out_root=tiny_corpus + "/o")
    blocks = chunk.run(spark, cfg, load_docs(spark, cfg))
    assert set(blocks.columns) == {"topic", "doc_id", "block_id", "order", "parent_path", "text", "n_tokens"}
    assert blocks.count() >= 8  # >=4 heading blocks/doc x small docs
    assert blocks.filter("n_tokens <= 0").count() == 0
