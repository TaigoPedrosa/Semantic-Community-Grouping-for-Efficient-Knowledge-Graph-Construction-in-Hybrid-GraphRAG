from __future__ import annotations


def test_discover_and_load(spark, tiny_corpus):
    from scg.spark.config import SparkPipelineConfig
    from scg.spark.corpus import discover_topics, load_docs, load_questions

    cfg = SparkPipelineConfig(corpus_root=tiny_corpus, out_root=tiny_corpus + "/out")
    topics = {t for t, _ in discover_topics(tiny_corpus)}
    assert topics == {"people/Alice", "sci/Atoms"}

    docs = load_docs(spark, cfg)
    assert docs.count() == 4
    assert set(docs.columns) == {"topic", "doc_id", "text"}

    qs = load_questions(spark, cfg)
    assert qs.count() == 4
    assert set(r.question_type for r in qs.collect()) <= {"single-fact", "multi_fact", "summary"}
