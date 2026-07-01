from __future__ import annotations


def test_merge_folds_and_is_deterministic(spark):
    from pyspark.sql import Row
    from scg.spark import schemas
    from scg.spark.config import SparkPipelineConfig
    from scg.spark.stages import merge

    cfg = SparkPipelineConfig(corpus_root="/c", out_root="/o")
    e1 = '{"entities":[{"name":"A","type":"T","attributes":{"x":"1"}}],"relationships":[],"triples":[]}'
    e2 = '{"entities":[{"name":"A","type":"T","attributes":{"y":"2"}}],"relationships":[],"triples":[{"head":"A","relation":"r","tail":"B"}]}'
    df = spark.createDataFrame(
        [Row(topic="t", community_id="c0", extraction_json=e1),
         Row(topic="t", community_id="c1", extraction_json=e2)], schema=schemas.EXTRACTIONS)
    out = merge.run(spark, cfg, df)
    ents = out["entities"].collect()
    assert len(ents) == 1
    assert ents[0].attributes == {"x": "1", "y": "2"}  # attribute union
    assert out["triples"].count() == 1
