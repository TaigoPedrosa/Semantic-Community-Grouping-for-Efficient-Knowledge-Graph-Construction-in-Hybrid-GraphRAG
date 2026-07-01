from __future__ import annotations


def test_extract_emits_json_per_community(spark, tiny_corpus):
    def _stub_embed(texts, model):
        return [[float(ord(t[0]) % 2), float(len(t) % 7), 0.0] for t in texts]

    def _stub_induce(chunks):
        from scg.engine.types import Ontology

        return Ontology(entity_types=["Person"], relation_types=["knows"], attribute_types=["role"])

    def _stub_extract(members, ontology):
        from scg.engine.types import Entity, ExtractionResult, Triple

        ents = [Entity(name=f"E{i}", type="T") for i, _ in enumerate(members)]
        tris = [Triple(head="E0", relation="rel", tail=f"E{i}") for i in range(1, len(members))]
        return ExtractionResult(entities=ents, triples=tris)

    import json

    from scg.spark.config import SparkPipelineConfig
    from scg.spark.corpus import load_docs
    from scg.spark.stages import chunk, cluster, embed, extract, ontology

    cfg = SparkPipelineConfig(
        corpus_root=tiny_corpus,
        out_root=tiny_corpus + "/o",
        max_community_tokens=5000,
    )

    docs = load_docs(spark, cfg)
    blocks = chunk.run(spark, cfg, docs)
    blocks_emb = embed.run(spark, cfg, blocks, embed_fn=_stub_embed)
    comms = cluster.run(spark, cfg, blocks_emb)
    onto = ontology.run(spark, cfg, blocks, induce_fn=_stub_induce)

    out = extract.run(spark, cfg, comms, onto, extract_fn=_stub_extract)

    assert set(out.columns) == {"topic", "community_id", "extraction_json"}
    assert out.count() == comms.count()

    first = out.first()
    payload = json.loads(first.extraction_json)
    assert "entities" in payload
