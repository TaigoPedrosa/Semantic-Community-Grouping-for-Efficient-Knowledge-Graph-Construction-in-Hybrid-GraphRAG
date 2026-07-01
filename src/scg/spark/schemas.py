from __future__ import annotations

from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    LongType,
    MapType,
    StringType,
    StructField,
    StructType,
)

_S = StringType()
_ARR_S = ArrayType(_S)
_EMB = ArrayType(DoubleType())

DOCS = StructType([StructField("topic", _S), StructField("doc_id", _S), StructField("text", _S)])
BLOCKS = StructType([
    StructField("topic", _S), StructField("doc_id", _S), StructField("block_id", _S),
    StructField("order", LongType()), StructField("parent_path", _ARR_S),
    StructField("text", _S), StructField("n_tokens", LongType()),
])
BLOCKS_EMB = StructType(BLOCKS.fields + [StructField("embedding", _EMB)])
ONTOLOGY = StructType([
    StructField("topic", _S), StructField("entity_types", _ARR_S),
    StructField("relation_types", _ARR_S), StructField("attribute_types", _ARR_S),
])
COMMUNITIES = StructType([
    StructField("topic", _S), StructField("community_id", _S),
    StructField("member_block_ids", _ARR_S), StructField("member_texts", _ARR_S),
    StructField("n_tokens", LongType()),
])
EXTRACTIONS = StructType([
    StructField("topic", _S), StructField("community_id", _S),
    StructField("extraction_json", _S),
])
ENTITIES = StructType([
    StructField("topic", _S), StructField("name", _S), StructField("type", _S),
    StructField("attributes", MapType(_S, _S)),
])
RELATIONSHIPS = StructType([
    StructField("topic", _S), StructField("source", _S), StructField("relation", _S),
    StructField("target", _S), StructField("description", _S),
])
TRIPLES = StructType([
    StructField("topic", _S), StructField("head", _S), StructField("relation", _S),
    StructField("tail", _S),
])
ENTITY_INDEX = StructType([
    StructField("topic", _S), StructField("text", _S), StructField("embedding", _EMB),
])
CHUNK_INDEX = StructType([
    StructField("topic", _S), StructField("block_id", _S), StructField("text", _S),
    StructField("embedding", _EMB),
])
QUESTIONS = StructType([
    StructField("topic", _S), StructField("question", _S), StructField("question_type", _S),
    StructField("answer", _S), StructField("gold_statements", _ARR_S), StructField("ref_urls", _ARR_S),
])
PREDICTIONS = StructType([
    StructField("topic", _S), StructField("question", _S), StructField("question_type", _S),
    StructField("retrieval_mode", _S), StructField("answer", _S),
])
