from __future__ import annotations


def test_index_builds_entity_and_chunk(spark, tiny_corpus):
    def _stub_embed(texts, model):
        return [[float(len(t)), 0.0, 0.0] for t in texts]

    def _stub_induce(chunks):
        from scg.engine.types import Ontology

        return Ontology(entity_types=["Person"], relation_types=["knows"], attribute_types=["role"])

    def _stub_extract(members, ontology):
        from scg.engine.types import Entity, ExtractionResult, Relationship, Triple

        ents = [Entity(name=f"E{i}", type="T", attributes={"role": f"r{i}"}) for i, _ in enumerate(members)]
        rels = [Relationship(source="E0", relation="knows", target=f"E{i}") for i in range(1, len(members))]
        tris = [Triple(head="E0", relation="rel", tail=f"E{i}") for i in range(1, len(members))]
        return ExtractionResult(entities=ents, relationships=rels, triples=tris)

    from scg.spark.config import SparkPipelineConfig
    from scg.spark.corpus import load_docs
    from scg.spark.stages import chunk, cluster, embed, extract, index, merge, ontology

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
    extractions = extract.run(spark, cfg, comms, onto, extract_fn=_stub_extract)
    graph = merge.run(spark, cfg, extractions)

    out = index.run(spark, cfg, graph, blocks_emb, embed_fn=_stub_embed)

    assert set(out["entity_index"].columns) == {"topic", "text", "embedding"}
    assert set(out["chunk_index"].columns) == {"topic", "block_id", "text", "embedding"}
    assert out["chunk_index"].count() == blocks_emb.count()
    assert out["entity_index"].count() >= 1
