from __future__ import annotations

import numpy as np

from scg.engine.clustering.community import _split_community
from scg.engine.config import PipelineConfig
from scg.engine.types import Community


def _weight(member_ids: list[str], chunk_weights: dict[str, int]) -> int:
    return sum(chunk_weights[cid] for cid in member_ids)


def _pack_by_order(
    member_ids: list[str],
    chunk_weights: dict[str, int],
    id_index: dict[str, int],
    max_tokens: int,
) -> list[list[str]]:
    ordered = sorted(member_ids, key=lambda cid: id_index[cid])
    bins: list[list[str]] = []
    current: list[str] = []
    running = 0
    for cid in ordered:
        w = chunk_weights[cid]
        if current and running + w > max_tokens:
            bins.append(current)
            current, running = [], 0
        current.append(cid)
        running += w
    if current:
        bins.append(current)
    return bins


def _centroid(member_ids: list[str], embeddings: np.ndarray, id_index: dict[str, int]) -> np.ndarray:
    rows = embeddings[[id_index[cid] for cid in member_ids]]
    return np.asarray(rows.mean(axis=0))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom else 0.0


def _enforce_max(
    communities: list[Community],
    embeddings: np.ndarray,
    id_index: dict[str, int],
    chunk_weights: dict[str, int],
    config: PipelineConfig,
    max_tokens: int,
) -> tuple[list[Community], list[str]]:
    kept: list[Community] = []
    noise_ids: list[str] = []
    for community in communities:
        if community.is_noise:
            noise_ids.extend(community.member_chunk_ids)
            continue
        if _weight(community.member_chunk_ids, chunk_weights) <= max_tokens:
            kept.append(community)
            continue
        for child in _split_community(
            community, embeddings, id_index, config, max_tokens, chunk_weights,
            prefix=f"{community.label}_",
        ):
            if child.is_noise:
                noise_ids.extend(child.member_chunk_ids)
            elif _weight(child.member_chunk_ids, chunk_weights) <= max_tokens:
                kept.append(child)
            else:  # cohesive but still too big — pack by reading order to guarantee budget
                for packed in _pack_by_order(
                    child.member_chunk_ids, chunk_weights, id_index, max_tokens
                ):
                    kept.append(Community(id=child.id, member_chunk_ids=packed, label=child.label))
    return kept, noise_ids


def _reassign_noise(
    communities: list[Community],
    noise_ids: list[str],
    embeddings: np.ndarray,
    id_index: dict[str, int],
    chunk_weights: dict[str, int],
    max_tokens: int,
) -> list[Community]:
    if not communities:
        return [Community(id="c0", member_chunk_ids=list(noise_ids), label="c0")]
    members = [list(c.member_chunk_ids) for c in communities]
    centroids = [_centroid(m, embeddings, id_index) for m in members]
    leftover: list[str] = []
    for cid in sorted(noise_ids, key=lambda c: id_index[c]):
        vec = embeddings[id_index[cid]]
        order = sorted(range(len(members)), key=lambda i: _cosine(vec, centroids[i]), reverse=True)
        placed = False
        for i in order:
            if _weight(members[i], chunk_weights) + chunk_weights[cid] <= max_tokens:
                members[i].append(cid)
                placed = True
                break
        if not placed:
            leftover.append(cid)
    result = [Community(id=c.id, member_chunk_ids=m, label=c.label)
              for c, m in zip(communities, members, strict=True)]
    for packed in _pack_by_order(leftover, chunk_weights, id_index, max_tokens):
        result.append(Community(id=f"x{len(result)}", member_chunk_ids=packed, label="x"))
    return result


def _merge_small(
    communities: list[Community],
    embeddings: np.ndarray,
    id_index: dict[str, int],
    chunk_weights: dict[str, int],
    min_tokens: int,
    max_tokens: int,
) -> list[Community]:
    members = [list(c.member_chunk_ids) for c in communities]
    while True:
        small = [i for i, m in enumerate(members) if m and _weight(m, chunk_weights) < min_tokens]
        if not small:
            break
        i = min(small, key=lambda j: _weight(members[j], chunk_weights))
        ci = _centroid(members[i], embeddings, id_index)
        candidates = [
            j for j in range(len(members))
            if j != i and members[j]
            and _weight(members[j], chunk_weights) + _weight(members[i], chunk_weights) <= max_tokens
        ]
        if not candidates:
            break  # cannot merge without breaching max — leave this small community
        j = max(candidates, key=lambda k: _cosine(ci, _centroid(members[k], embeddings, id_index)))
        members[j].extend(members[i])
        members[i] = []
    return [m for m in members if m]


def segment_to_token_range(
    communities: list[Community],
    embeddings: np.ndarray,
    id_index: dict[str, int],
    chunk_weights: dict[str, int],
    config: PipelineConfig,
    *,
    min_tokens: int,
    max_tokens: int,
) -> list[Community]:
    kept, noise_ids = _enforce_max(
        communities, embeddings, id_index, chunk_weights, config, max_tokens
    )
    with_noise = _reassign_noise(
        kept, noise_ids, embeddings, id_index, chunk_weights, max_tokens
    )
    merged = _merge_small(
        with_noise, embeddings, id_index, chunk_weights, min_tokens, max_tokens
    )
    return [
        Community(id=f"c{i}", member_chunk_ids=m, label=f"c{i}")
        for i, m in enumerate(merged)
    ]
