from __future__ import annotations


def test_ontology_one_row_per_topic(spark, tiny_corpus):
    def _stub_induce(chunks):
        from scg.engine.types import Ontology
        return Ontology(entity_types=["Person"], relation_types=["knows"], attribute_types=["role"])

    from scg.spark.config import SparkPipelineConfig
    from scg.spark.corpus import load_docs
    from scg.spark.stages import chunk, ontology
    cfg = SparkPipelineConfig(corpus_root=tiny_corpus, out_root=tiny_corpus + "/o")
    blocks = chunk.run(spark, cfg, load_docs(spark, cfg))
    out = ontology.run(spark, cfg, blocks, induce_fn=_stub_induce)
    rows = {r.topic: r for r in out.collect()}
    assert set(rows) == {"people/Alice", "sci/Atoms"}
    assert rows["people/Alice"].entity_types == ["Person"]
