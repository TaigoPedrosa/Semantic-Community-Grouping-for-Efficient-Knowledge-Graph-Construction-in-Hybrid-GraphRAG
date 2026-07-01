from __future__ import annotations

from scg.engine.config import PipelineConfig
from pydantic import BaseModel, Field


def _default_algorithm() -> PipelineConfig:
    return PipelineConfig(extraction_model="gpt-4o-mini", embedding_model="text-embedding-3-small")


class SparkPipelineConfig(BaseModel):
    corpus_root: str
    out_root: str
    algorithm: PipelineConfig = Field(default_factory=_default_algorithm)
    max_block_tokens: int = 5000
    max_community_tokens: int = 5000
    min_community_tokens: int = 0
    top_k_fact: int = 5
    top_k_summary: int = 10
    qa_model: str = "gpt-4o-mini"
    proxy_base_url: str = "http://localhost:8080/v1"
    audit_tag_prefix: str = "spark"
    master: str = "local[*]"
    shuffle_partitions: int = 64
    llm_partitions: int = 64  # repartition LLM-bound stages so Spark issues this many concurrent calls
    overwrite: bool = False
    retrieval_modes: tuple[str, ...] = ("flat", "graph", "hybrid")
