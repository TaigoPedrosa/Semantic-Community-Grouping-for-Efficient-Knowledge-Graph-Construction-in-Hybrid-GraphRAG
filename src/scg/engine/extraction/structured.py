from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from openai import OpenAI
from pydantic import BaseModel, Field

from scg.engine.config import PipelineConfig
from scg.engine.extraction import prompts
from scg.engine.extraction.ratelimit import get_limiter
from scg.engine.llm import get_client
from scg.engine.types import (
    Chunk,
    Entity,
    ExtractionResult,
    Ontology,
    Relationship,
    Triple,
)


# OpenAI strict structured outputs reject free-form maps (dict[str, str] becomes an
# object with additionalProperties and no fixed keys), so attributes travel the wire
# as an explicit list of key/value pairs and are folded back into a dict downstream.
class _AttributeModel(BaseModel):
    key: str
    value: str


class _EntityModel(BaseModel):
    name: str
    type: str
    attributes: list[_AttributeModel] = Field(default_factory=list)


class _RelationshipModel(BaseModel):
    source: str
    target: str
    relation: str
    description: str | None = None


class _TripleModel(BaseModel):
    head: str
    relation: str
    tail: str


class _EntitiesResponse(BaseModel):
    entities: list[_EntityModel] = Field(default_factory=list)


class _RelationshipsResponse(BaseModel):
    relationships: list[_RelationshipModel] = Field(default_factory=list)


class _TriplesResponse(BaseModel):
    triples: list[_TripleModel] = Field(default_factory=list)


class _SummaryResponse(BaseModel):
    summary: str = ""


class _ExtractionResponse(BaseModel):
    entities: list[_EntityModel] = Field(default_factory=list)
    relationships: list[_RelationshipModel] = Field(default_factory=list)
    triples: list[_TripleModel] = Field(default_factory=list)
    summary: str = ""


class _LeanEntityModel(BaseModel):
    name: str
    type: str


# Less-verbose wire format: entities carry name+type only; relations and attributes both ride as
# flat triples (attribute = [entity, key, value]). Folded back into the same ExtractionResult shape.
class _LeanExtractionResponse(BaseModel):
    entities: list[_LeanEntityModel] = Field(default_factory=list)
    triples: list[_TripleModel] = Field(default_factory=list)
    attributes: list[_TripleModel] = Field(default_factory=list)


class _SchemaResponse(BaseModel):
    entity_types: list[str] = Field(default_factory=list)
    relation_types: list[str] = Field(default_factory=list)
    attribute_types: list[str] = Field(default_factory=list)


@dataclass
class UsageRecord:
    method: str
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    per_call_latency_s: list[float] = field(default_factory=list)
    # per_chunk fans calls out across threads that share one record, so every
    # mutation of the counters below is serialised.
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, usage: object | None, latency_s: float) -> None:
        with self._lock:
            self.calls += 1
            self.latency_s += latency_s
            self.per_call_latency_s.append(latency_s)
            if usage is not None:
                self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
                self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)


def _to_entities(models: list[_EntityModel]) -> list[Entity]:
    return [
        Entity(name=m.name, type=m.type, attributes={a.key: a.value for a in m.attributes})
        for m in models
    ]


def _to_relationships(models: list[_RelationshipModel]) -> list[Relationship]:
    return [
        Relationship(source=m.source, target=m.target, relation=m.relation, description=m.description)
        for m in models
    ]


def _lean_to_result(response: _LeanExtractionResponse) -> tuple[list[Entity], list[Relationship], list[Triple]]:
    attrs_by_entity: dict[str, dict[str, str]] = {}
    for a in response.attributes:
        attrs_by_entity.setdefault(a.head.strip(), {})[a.relation] = a.tail
    entities = [
        Entity(name=e.name, type=e.type, attributes=attrs_by_entity.get(e.name.strip(), {}))
        for e in response.entities
    ]
    relationships = [
        Relationship(source=t.head, target=t.tail, relation=t.relation) for t in response.triples
    ]
    return entities, relationships, _to_triples(response.triples)


def _to_triples(models: list[_TripleModel]) -> list[Triple]:
    return [Triple(head=m.head, relation=m.relation, tail=m.tail) for m in models]


def _parse(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
    response_format: type[BaseModel],
    usage: UsageRecord,
) -> BaseModel:
    # tenacity owns retries (see ratelimit), so disable the SDK's own retry loop.
    # Caching + cost/token logging live in the llm-proxy that OPENAI_BASE_URL points at,
    # so every call flows through it; there is no client-side cache here.
    client = client.with_options(max_retries=0)

    def do_call() -> tuple[BaseModel, Mapping[str, str]]:
        start = time.perf_counter()
        raw = client.chat.completions.with_raw_response.parse(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=response_format,
        )
        elapsed = time.perf_counter() - start
        completion = raw.parse()
        usage.add(getattr(completion, "usage", None), elapsed)
        parsed = completion.choices[0].message.parsed
        return (parsed if parsed is not None else response_format()), raw.headers

    return get_limiter().call(do_call)


def induce_schema(
    chunks: list[Chunk],
    config: PipelineConfig,
    *,
    client: OpenAI | None = None,
    usage: UsageRecord | None = None,
) -> Ontology:
    client = client or get_client()
    usage = usage if usage is not None else UsageRecord(method="schema")
    response = _parse(
        client,
        config.extraction_model,
        prompts.SYSTEM_SCHEMA,
        prompts.schema_user(chunks),
        _SchemaResponse,
        usage,
    )
    assert isinstance(response, _SchemaResponse)
    return Ontology(
        entity_types=response.entity_types,
        relation_types=response.relation_types,
        attribute_types=response.attribute_types,
    )


def one_shot_extract(
    chunks: list[Chunk],
    config: PipelineConfig,
    ontology: Ontology | None = None,
    *,
    glean: bool = False,
    document_text: str | None = None,
    example: bool = False,
    finer: bool = False,
    lean: bool = False,
    client: OpenAI | None = None,
    usage: UsageRecord | None = None,
) -> ExtractionResult:
    client = client or get_client()
    usage = usage if usage is not None else UsageRecord(method="one_shot")
    if lean:
        lean_response = _parse(
            client,
            config.extraction_model,
            prompts.system_extraction_lean(ontology, finer=finer),
            prompts.one_shot_user(chunks, document_text),
            _LeanExtractionResponse,
            usage,
        )
        assert isinstance(lean_response, _LeanExtractionResponse)
        entities, relationships, triples = _lean_to_result(lean_response)
        return ExtractionResult(
            entities=entities, relationships=relationships, triples=triples,
            summary="", source_chunk_ids=[c.id for c in chunks],
        )
    system = prompts.system_extraction(ontology, example=example, finer=finer)
    response = _parse(
        client,
        config.extraction_model,
        system,
        prompts.one_shot_user(chunks, document_text),
        _ExtractionResponse,
        usage,
    )
    assert isinstance(response, _ExtractionResponse)
    entities = _to_entities(response.entities)
    relationships = _to_relationships(response.relationships)
    triples = _to_triples(response.triples)
    summary = response.summary

    if glean:
        prior = _ExtractionResponse(
            entities=response.entities,
            relationships=response.relationships,
            triples=response.triples,
            summary=response.summary,
        )
        extra = _parse(
            client,
            config.extraction_model,
            system,
            prompts.gleaning_user(chunks, prior.model_dump_json(), document_text),
            _ExtractionResponse,
            usage,
        )
        assert isinstance(extra, _ExtractionResponse)
        entities = _merge_entities(entities, _to_entities(extra.entities))
        relationships = _merge_relationships(relationships, _to_relationships(extra.relationships))
        triples = _merge_triples(triples, _to_triples(extra.triples))

    return ExtractionResult(
        entities=entities,
        relationships=relationships,
        triples=triples,
        summary=summary,
        source_chunk_ids=[c.id for c in chunks],
    )


def progressive_extract(
    chunks: list[Chunk],
    config: PipelineConfig,
    ontology: Ontology | None = None,
    *,
    client: OpenAI | None = None,
    usage: UsageRecord | None = None,
) -> ExtractionResult:
    client = client or get_client()
    usage = usage if usage is not None else UsageRecord(method="progressive")
    model = config.extraction_model

    ents_resp = _parse(
        client,
        model,
        prompts.SYSTEM_ENTITIES,
        prompts.entities_user(chunks, ontology),
        _EntitiesResponse,
        usage,
    )
    assert isinstance(ents_resp, _EntitiesResponse)
    entities = _to_entities(ents_resp.entities)
    entities_json = _EntitiesResponse(entities=ents_resp.entities).model_dump_json()

    rels_resp = _parse(
        client,
        model,
        prompts.SYSTEM_RELATIONSHIPS,
        prompts.relationships_user(chunks, entities_json),
        _RelationshipsResponse,
        usage,
    )
    assert isinstance(rels_resp, _RelationshipsResponse)
    relationships = _to_relationships(rels_resp.relationships)
    relationships_json = _RelationshipsResponse(relationships=rels_resp.relationships).model_dump_json()

    triples_resp = _parse(
        client,
        model,
        prompts.SYSTEM_TRIPLES,
        prompts.triples_user(chunks, entities_json, relationships_json),
        _TriplesResponse,
        usage,
    )
    assert isinstance(triples_resp, _TriplesResponse)
    triples = _to_triples(triples_resp.triples)

    summary_resp = _parse(
        client,
        model,
        prompts.SYSTEM_SUMMARY,
        prompts.summary_user(chunks, entities_json, relationships_json),
        _SummaryResponse,
        usage,
    )
    assert isinstance(summary_resp, _SummaryResponse)

    return ExtractionResult(
        entities=entities,
        relationships=relationships,
        triples=triples,
        summary=summary_resp.summary,
        source_chunk_ids=[c.id for c in chunks],
    )


def per_chunk_extract(
    chunks: list[Chunk],
    config: PipelineConfig,
    ontology: Ontology | None = None,
    *,
    client: OpenAI | None = None,
    usage: UsageRecord | None = None,
    max_workers: int | None = None,
) -> ExtractionResult:
    client = client or get_client()
    usage = usage if usage is not None else UsageRecord(method="per_chunk")

    entities: list[Entity] = []
    relationships: list[Relationship] = []
    triples: list[Triple] = []
    summaries: list[str] = []

    if not chunks:
        return ExtractionResult(summary="", source_chunk_ids=[])

    # The per-chunk calls are independent; fan them out, but cap threads at the
    # limiter's global concurrency (it is what actually bounds API throughput).
    workers = max_workers if max_workers is not None else min(len(chunks), get_limiter().max_concurrency)

    def extract_one(chunk: Chunk) -> ExtractionResult:
        return one_shot_extract([chunk], config, ontology, glean=False, client=client, usage=usage)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        partials = list(pool.map(extract_one, chunks))  # map preserves chunk order

    for partial in partials:
        entities = _merge_entities(entities, partial.entities)
        relationships = _merge_relationships(relationships, partial.relationships)
        triples = _merge_triples(triples, partial.triples)
        if partial.summary:
            summaries.append(partial.summary)

    return ExtractionResult(
        entities=entities,
        relationships=relationships,
        triples=triples,
        summary=" ".join(summaries),
        source_chunk_ids=[c.id for c in chunks],
    )


def _pack_windows(chunks: list[Chunk], target_tokens: int) -> list[list[Chunk]]:
    # Pack consecutive (reading-order) chunks into windows of about target_tokens, so each
    # extraction call sees a focused span instead of the whole document. This is the coverage
    # lever Youtu gets from chunk_size=5000: a small window is extracted exhaustively, where a
    # whole-document one-shot triages and drops the long tail.
    windows: list[list[Chunk]] = []
    current: list[Chunk] = []
    current_tokens = 0
    for chunk in chunks:
        tokens = len(chunk.text) // 4 + 1
        if current and current_tokens + tokens > target_tokens:
            windows.append(current)
            current, current_tokens = [], 0
        current.append(chunk)
        current_tokens += tokens
    if current:
        windows.append(current)
    return windows


def windowed_extract(
    chunks: list[Chunk],
    config: PipelineConfig,
    ontology: Ontology | None = None,
    *,
    target_tokens: int = 5000,
    example: bool = True,
    finer: bool = False,
    lean: bool = False,
    client: OpenAI | None = None,
    usage: UsageRecord | None = None,
) -> ExtractionResult:
    client = client or get_client()
    usage = usage if usage is not None else UsageRecord(method="windowed")
    windows = _pack_windows(chunks, target_tokens)

    entities: list[Entity] = []
    relationships: list[Relationship] = []
    triples: list[Triple] = []
    summaries: list[str] = []

    if not windows:
        return ExtractionResult(summary="", source_chunk_ids=[])

    workers = min(len(windows), get_limiter().max_concurrency) or 1

    def extract_one(window: list[Chunk]) -> ExtractionResult:
        return one_shot_extract(window, config, ontology, glean=False, example=example,
                                finer=finer, lean=lean, client=client, usage=usage)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        partials = list(pool.map(extract_one, windows))  # map preserves window order

    for partial in partials:
        entities = _merge_entities(entities, partial.entities)
        relationships = _merge_relationships(relationships, partial.relationships)
        triples = _merge_triples(triples, partial.triples)
        if partial.summary:
            summaries.append(partial.summary)

    return ExtractionResult(
        entities=entities,
        relationships=relationships,
        triples=triples,
        summary=" ".join(summaries),
        source_chunk_ids=[c.id for c in chunks],
    )


def _merge_entities(base: list[Entity], extra: list[Entity]) -> list[Entity]:
    # Same entity can surface in several windows with different attributes; keep the first
    # name/type but union the attributes so per-window descriptive coverage accumulates
    # (mirrors Youtu's _find_or_create_entity merging properties across chunks).
    by_key: dict[str, Entity] = {}
    order: list[str] = []
    for entity in [*base, *extra]:
        key = entity.name.strip().lower()
        if not key:
            continue
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = Entity(name=entity.name, type=entity.type, attributes=dict(entity.attributes))
            order.append(key)
        else:
            for attr_key, attr_value in entity.attributes.items():
                existing.attributes.setdefault(attr_key, attr_value)
            if not existing.type and entity.type:
                existing.type = entity.type
    return [by_key[key] for key in order]


def _merge_relationships(
    base: list[Relationship], extra: list[Relationship]
) -> list[Relationship]:
    seen = {(r.source.strip().lower(), r.relation.strip().lower(), r.target.strip().lower()) for r in base}
    merged = list(base)
    for rel in extra:
        key = (rel.source.strip().lower(), rel.relation.strip().lower(), rel.target.strip().lower())
        if key not in seen:
            seen.add(key)
            merged.append(rel)
    return merged


def _merge_triples(base: list[Triple], extra: list[Triple]) -> list[Triple]:
    seen = {(t.head.strip().lower(), t.relation.strip().lower(), t.tail.strip().lower()) for t in base}
    merged = list(base)
    for triple in extra:
        key = (triple.head.strip().lower(), triple.relation.strip().lower(), triple.tail.strip().lower())
        if key not in seen:
            seen.add(key)
            merged.append(triple)
    return merged
