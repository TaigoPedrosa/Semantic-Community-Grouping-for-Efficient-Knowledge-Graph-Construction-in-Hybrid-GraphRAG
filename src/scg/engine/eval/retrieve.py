from __future__ import annotations

import numpy as np
from openai import OpenAI

from scg.engine.types import Chunk, ExtractionResult


def index_texts(result: ExtractionResult) -> list[str]:
    texts: list[str] = []
    for e in result.entities:
        attrs = "; ".join(f"{k}={v}" for k, v in e.attributes.items())
        suffix = f" — {attrs}" if attrs else ""
        texts.append(f"{e.name} ({e.type}){suffix}")
    for r in result.relationships:
        texts.append(f"{r.source} {r.relation} {r.target}")
    for t in result.triples:
        texts.append(f"{t.head} {t.relation} {t.tail}")
    return texts


_MAX_EMBED_BATCH = 2048      # OpenAI: at most 2048 inputs per request
_MAX_EMBED_TOKENS = 250_000  # OpenAI: 300k tokens per request — stay safely under
_MAX_INPUT_TOKENS = 8191     # OpenAI: per-input embedding limit


def _embed(texts: list[str], *, client: OpenAI, model: str) -> np.ndarray:
    # Batch by BOTH input count and token budget: indexing full chunk texts (not just short
    # entity strings) can blow past the 300k-token/request limit well before 2048 inputs.
    if not texts:
        return np.zeros((0, 1), dtype="float32")
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    prepared: list[tuple[str, int]] = []
    for text in texts:
        ids = enc.encode(text, disallowed_special=())
        if len(ids) > _MAX_INPUT_TOKENS:
            prepared.append((enc.decode(ids[:_MAX_INPUT_TOKENS]), _MAX_INPUT_TOKENS))
        else:
            prepared.append((text, len(ids)))

    vectors: list[list[float]] = []
    i = 0
    while i < len(prepared):
        batch: list[str] = []
        tokens = 0
        while i < len(prepared) and len(batch) < _MAX_EMBED_BATCH and (
            not batch or tokens + prepared[i][1] <= _MAX_EMBED_TOKENS
        ):
            batch.append(prepared[i][0])
            tokens += prepared[i][1]
            i += 1
        resp = client.embeddings.create(model=model, input=batch)
        vectors.extend(d.embedding for d in resp.data)
    return np.array(vectors, dtype="float32")


def _top_k(query_vec: np.ndarray, matrix: np.ndarray, texts: list[str], k: int) -> list[str]:
    if matrix.shape[0] == 0:
        return []
    qn = query_vec / (np.linalg.norm(query_vec) + 1e-9)
    mn = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)
    sims = mn @ qn
    order = np.argsort(-sims)[:k]
    return [texts[i] for i in order]


class GraphIndex:
    def __init__(self, texts: list[str], matrix: np.ndarray, model: str) -> None:
        self._texts = texts
        self._matrix = matrix
        self._model = model

    @classmethod
    def from_extraction(cls, result: ExtractionResult, *, client: OpenAI,
                        model: str = "text-embedding-3-small") -> "GraphIndex":
        texts = index_texts(result)
        return cls(texts, _embed(texts, client=client, model=model), model)

    def retrieve(self, question: str, k: int = 12, *, client: OpenAI) -> list[str]:
        q = _embed([question], client=client, model=self._model)
        if q.shape[0] == 0:
            return []
        return _top_k(q[0], self._matrix, self._texts, k)


class ChunkIndex:
    def __init__(self, texts: list[str], matrix: np.ndarray, model: str) -> None:
        self._texts = texts
        self._matrix = matrix
        self._model = model

    @classmethod
    def from_chunks(cls, chunks: list[Chunk], *, client: OpenAI,
                    model: str = "text-embedding-3-small") -> "ChunkIndex":
        texts = [c.text for c in chunks]
        return cls(texts, _embed(texts, client=client, model=model), model)

    def retrieve(self, question: str, k: int = 12, *, client: OpenAI) -> list[str]:
        q = _embed([question], client=client, model=self._model)
        if q.shape[0] == 0:
            return []
        return _top_k(q[0], self._matrix, self._texts, k)


def hybrid_retrieve(
    question: str,
    graph_index: GraphIndex,
    chunk_index: ChunkIndex,
    *,
    k_graph: int,
    k_flat: int,
    client: OpenAI,
) -> list[str]:
    graph_hits = graph_index.retrieve(question, k_graph, client=client)
    chunk_hits = chunk_index.retrieve(question, k_flat, client=client)
    return list(dict.fromkeys(graph_hits + chunk_hits))
