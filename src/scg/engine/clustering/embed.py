from __future__ import annotations

from typing import Protocol

import numpy as np

from scg.engine.config import PipelineConfig
from scg.engine.llm import get_client
from scg.engine.tokens import TokenCounter
from scg.engine.types import Chunk

# OpenAI embeddings cap each request at 2048 inputs AND 300k tokens; pack under both.
# Each individual input is also capped at the model's 8192-token context window.
_OPENAI_MAX_BATCH = 2048
_OPENAI_MAX_INPUT_TOKENS = 8191


class EmbedFn(Protocol):
    def __call__(self, texts: list[str], model: str) -> list[list[float]]: ...


def _openai_embed(texts: list[str], model: str) -> list[list[float]]:
    client = get_client()
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


def _token_batched(
    texts: list[str], counts: list[int], max_count: int, max_tokens: int
) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    running = 0
    for text, n in zip(texts, counts, strict=True):
        if current and (len(current) >= max_count or running + n > max_tokens):
            batches.append(current)
            current, running = [], 0
        current.append(text)
        running += n
    if current:
        batches.append(current)
    return batches


def embed_chunks(
    chunks: list[Chunk],
    config: PipelineConfig,
    *,
    embed_fn: EmbedFn | None = None,
    batch_size: int = _OPENAI_MAX_BATCH,
    max_input_tokens: int = _OPENAI_MAX_INPUT_TOKENS,
) -> tuple[list[str], np.ndarray]:
    embed = embed_fn if embed_fn is not None else _openai_embed
    chunk_ids = [chunk.id for chunk in chunks]
    counter = TokenCounter()
    texts = [counter.truncate(chunk.text, max_input_tokens) for chunk in chunks]
    counts = [counter.count(text) for text in texts]
    vectors: list[list[float]] = []
    for batch in _token_batched(texts, counts, batch_size, config.max_batch_tokens):
        vectors.extend(embed(batch, config.embedding_model))
    matrix = np.asarray(vectors, dtype=np.float64)
    return chunk_ids, matrix
