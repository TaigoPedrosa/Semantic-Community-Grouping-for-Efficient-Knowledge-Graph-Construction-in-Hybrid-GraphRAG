from __future__ import annotations


def test_full_pipeline_on_tiny_corpus(spark, tiny_corpus, tmp_path):
    def _stub_embed(texts, model):
        return [[float(len(t)), float(ord(t[0]) if t else 0)] + [0.0] * 6 for t in texts]

    def _stub_induce(chunks):
        from scg.engine.types import Ontology

        return Ontology(entity_types=["Person"], relation_types=["knows"], attribute_types=["role"])

    def _stub_extract(members, ontology):
        from scg.engine.types import Entity, ExtractionResult, Relationship, Triple

        ents = [Entity(name=f"E{i}", type="T", attributes={"role": f"r{i}"}) for i, _ in enumerate(members)]
        rels = [
            Relationship(source="E0", relation="knows", target=f"E{i}") for i in range(1, len(members))
        ]
        tris = [Triple(head="E0", relation="rel", tail=f"E{i}") for i in range(1, len(members))]
        return ExtractionResult(entities=ents, relationships=rels, triples=tris)

    def _stub_answer(question, contexts):
        return f"ANS[{len(contexts)}]"

    from scg.spark.config import SparkPipelineConfig
    from scg.spark.pipeline import run

    cfg = SparkPipelineConfig(corpus_root=tiny_corpus, out_root=str(tmp_path / "out"))
    stubs = {
        "embed_fn": _stub_embed,
        "induce_fn": _stub_induce,
        "extract_fn": _stub_extract,
        "answer_fn": _stub_answer,
    }
    paths = run(spark, cfg, stubs=stubs)
    preds = spark.read.parquet(paths["predictions"])
    assert preds.count() > 0
    assert {"flat", "graph", "hybrid"} == {r.retrieval_mode for r in preds.collect()}
    # idempotency: second run is a no-op read (no exception, same count)
    paths2 = run(spark, cfg, stubs=stubs)
    assert spark.read.parquet(paths2["predictions"]).count() == preds.count()
