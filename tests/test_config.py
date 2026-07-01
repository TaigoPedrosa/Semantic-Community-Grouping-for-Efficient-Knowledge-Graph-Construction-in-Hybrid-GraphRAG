from scg.spark.config import SparkPipelineConfig


def test_defaults_lock_models_and_no_floor():
    cfg = SparkPipelineConfig(corpus_root="/c", out_root="/o")
    assert cfg.algorithm.extraction_model == "gpt-4o-mini"
    assert cfg.algorithm.embedding_model == "text-embedding-3-small"
    assert cfg.min_community_tokens == 0
    assert cfg.max_community_tokens == 5000
    assert cfg.top_k_fact == 5 and cfg.top_k_summary == 10
