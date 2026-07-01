from __future__ import annotations

from pydantic import BaseModel

from scg.engine.extraction.structured import UsageRecord
from scg.engine.types import ExtractionResult


class Counts(BaseModel):
    entities: int
    relationships: int
    triples: int
    summary_chars: int


class TripleBinding(BaseModel):
    total: int
    bound: int
    unbound_heads: list[str]
    unbound_tails: list[str]

    @property
    def bound_fraction(self) -> float:
        return self.bound / self.total if self.total else 1.0


class OverlapRecall(BaseModel):
    method_a: str
    method_b: str
    a_total: int
    shared: int

    @property
    def recall(self) -> float:
        return self.shared / self.a_total if self.a_total else 0.0


class UsageSummary(BaseModel):
    method: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_s: float
    estimated_cost_usd: float


def _norm(name: str) -> str:
    return name.strip().lower()


def count(result: ExtractionResult) -> Counts:
    return Counts(
        entities=len(result.entities),
        relationships=len(result.relationships),
        triples=len(result.triples),
        summary_chars=len(result.summary),
    )


def triple_binding(result: ExtractionResult) -> TripleBinding:
    known = {_norm(e.name) for e in result.entities}
    unbound_heads: list[str] = []
    unbound_tails: list[str] = []
    bound = 0
    for triple in result.triples:
        head_ok = _norm(triple.head) in known
        tail_ok = _norm(triple.tail) in known
        if head_ok and tail_ok:
            bound += 1
        if not head_ok:
            unbound_heads.append(triple.head)
        if not tail_ok:
            unbound_tails.append(triple.tail)
    return TripleBinding(
        total=len(result.triples),
        bound=bound,
        unbound_heads=unbound_heads,
        unbound_tails=unbound_tails,
    )


def entity_overlap_recall(a: ExtractionResult, b: ExtractionResult, *, name_a: str, name_b: str) -> OverlapRecall:
    a_names = {_norm(e.name) for e in a.entities}
    b_names = {_norm(e.name) for e in b.entities}
    shared = len(a_names & b_names)
    return OverlapRecall(method_a=name_a, method_b=name_b, a_total=len(a_names), shared=shared)


def triple_overlap_recall(a: ExtractionResult, b: ExtractionResult, *, name_a: str, name_b: str) -> OverlapRecall:
    def key(result: ExtractionResult) -> set[tuple[str, str, str]]:
        return {(_norm(t.head), _norm(t.relation), _norm(t.tail)) for t in result.triples}

    a_keys = key(a)
    shared = len(a_keys & key(b))
    return OverlapRecall(method_a=name_a, method_b=name_b, a_total=len(a_keys), shared=shared)


_PRICE_PER_1K = {
    "prompt": 0.00025,
    "completion": 0.002,
}


def usage_summary(usage: UsageRecord, *, prompt_per_1k: float | None = None, completion_per_1k: float | None = None) -> UsageSummary:
    prompt_rate = _PRICE_PER_1K["prompt"] if prompt_per_1k is None else prompt_per_1k
    completion_rate = _PRICE_PER_1K["completion"] if completion_per_1k is None else completion_per_1k
    cost = (usage.prompt_tokens / 1000.0) * prompt_rate + (usage.completion_tokens / 1000.0) * completion_rate
    return UsageSummary(
        method=usage.method,
        calls=usage.calls,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        latency_s=usage.latency_s,
        estimated_cost_usd=round(cost, 6),
    )
