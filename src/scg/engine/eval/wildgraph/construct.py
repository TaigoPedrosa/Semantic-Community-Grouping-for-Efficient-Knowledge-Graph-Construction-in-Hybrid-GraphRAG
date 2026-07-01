from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from openai import LengthFinishReasonError

from scg.engine.clustering.community import cluster_chunks
from scg.engine.clustering.embed import embed_chunks
from scg.engine.clustering.segment import segment_to_token_range
from scg.engine.config import PipelineConfig
from scg.engine.extraction.ratelimit import get_limiter
from scg.engine.extraction.structured import (
    UsageRecord,
    _merge_entities,
    _merge_relationships,
    _merge_triples,
    one_shot_extract,
    windowed_extract,
)
from scg.engine.tokens import TokenCounter
from scg.engine.types import Chunk, Community, Entity, ExtractionResult, Ontology, Relationship, Triple


_OVERFLOW_WINDOW_TOKENS = 2000


def _extract_windowed(
    members: list[Chunk], config: PipelineConfig, ontology: Ontology | None,
    *, client: Any, usage: UsageRecord,
) -> ExtractionResult:
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    ids = enc.encode("\n\n".join(m.text for m in members), disallowed_special=())
    acc_e: list[Entity] = []
    acc_r: list[Relationship] = []
    acc_t: list[Triple] = []
    for start in range(0, len(ids), _OVERFLOW_WINDOW_TOKENS):
        window = [Chunk(id=f"{members[0].id}_ov{start}", doc_id=members[0].doc_id,
                        text=enc.decode(ids[start:start + _OVERFLOW_WINDOW_TOKENS]), order=start)]
        part = one_shot_extract(window, config, ontology, lean=True, finer=True,
                                client=client, usage=usage)
        acc_e = _merge_entities(acc_e, part.entities)
        acc_r = _merge_relationships(acc_r, part.relationships)
        acc_t = _merge_triples(acc_t, part.triples)
    return ExtractionResult(entities=acc_e, relationships=acc_r, triples=acc_t,
                            source_chunk_ids=[m.id for m in members])


def extract_community(
    members: list[Chunk], config: PipelineConfig, ontology: Ontology | None,
    *, client: Any, usage: UsageRecord,
) -> ExtractionResult:
    try:
        return one_shot_extract(members, config, ontology, lean=True, finer=True,
                                client=client, usage=usage)
    except LengthFinishReasonError:
        # A dense community can produce more triples than the model's max output (16k for
        # gpt-4o-mini), truncating the JSON. Re-extract it in small token windows so each
        # call's output fits, then merge — preserves coverage instead of dropping the region.
        return _extract_windowed(members, config, ontology, client=client, usage=usage)


def cluster_first_extract(
    chunks: list[Chunk],
    config: PipelineConfig,
    ontology: Ontology | None,
    *,
    client: Any,
    usage: UsageRecord,
    min_tokens: int = 3000,
    max_tokens: int = 30000,
    embed_fn: Any = None,
) -> tuple[ExtractionResult, list[Community]]:
    chunk_by_id = {c.id: c for c in chunks}
    chunk_ids, emb = embed_chunks(chunks, config, embed_fn=embed_fn)
    id_index = {cid: i for i, cid in enumerate(chunk_ids)}
    counter = TokenCounter()
    weights = {c.id: counter.count(c.text) for c in chunks}
    comms = segment_to_token_range(
        cluster_chunks(chunk_ids, emb, config),
        emb,
        id_index,
        weights,
        config,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
    )
    acc_e: list[Entity] = []
    acc_r: list[Relationship] = []
    acc_t: list[Triple] = []

    def _extract(community: Community) -> ExtractionResult:
        members = [chunk_by_id[cid] for cid in community.member_chunk_ids]
        return extract_community(members, config, ontology, client=client, usage=usage)

    # Communities are independent; extract them concurrently (one_shot_extract is a single
    # call each, so the sequential loop otherwise serialises hundreds of calls). pool.map
    # preserves order, keeping the first-wins merge deterministic.
    workers = min(len(comms), get_limiter().max_concurrency) or 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        extractions = list(pool.map(_extract, comms))
    for c, extraction in zip(comms, extractions, strict=True):
        c.extraction = extraction
        acc_e = _merge_entities(acc_e, extraction.entities)
        acc_r = _merge_relationships(acc_r, extraction.relationships)
        acc_t = _merge_triples(acc_t, extraction.triples)
    return (
        ExtractionResult(
            entities=acc_e,
            relationships=acc_r,
            triples=acc_t,
            source_chunk_ids=[c.id for c in chunks],
        ),
        comms,
    )


def build_baseline(
    chunks: list[Chunk],
    config: PipelineConfig,
    ontology: Ontology | None,
    *,
    client: Any,
    usage: UsageRecord,
) -> ExtractionResult:
    return windowed_extract(
        chunks, config, ontology,
        target_tokens=1200,
        lean=True,
        finer=True,
        client=client,
        usage=usage,
    )
