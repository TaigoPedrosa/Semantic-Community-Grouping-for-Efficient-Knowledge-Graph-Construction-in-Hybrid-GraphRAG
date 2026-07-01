from __future__ import annotations

from pydantic import BaseModel


class PipelineConfig(BaseModel):
    extraction_model: str = "gpt-5.4-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    max_batch_tokens: int = 60_000
    umap_n_neighbors: int = 15
    umap_n_components: int = 10
    umap_metric: str = "cosine"
    hdbscan_min_cluster_size: int = 5
    hdbscan_min_samples: int | None = None
    random_state: int = 42
