from __future__ import annotations

import numpy as np
from hdbscan import HDBSCAN
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from umap import UMAP

from scg.engine.config import PipelineConfig
from scg.engine.types import Community

_NOISE_LABEL = -1


def _umap_reduce(embeddings: np.ndarray, config: PipelineConfig) -> np.ndarray:
    n_samples = embeddings.shape[0]
    n_neighbors = max(2, min(config.umap_n_neighbors, n_samples - 1))
    n_components = max(2, min(config.umap_n_components, n_samples - 1))

    def _fit(init: str) -> np.ndarray:
        reducer = UMAP(
            n_neighbors=n_neighbors,
            n_components=n_components,
            metric=config.umap_metric,
            random_state=config.random_state,
            init=init,
        )
        return np.asarray(reducer.fit_transform(embeddings))

    # Spectral init (UMAP default) calls scipy eigsh per connected component and
    # raises "k >= N" when the kNN graph fragments into components smaller than
    # n_components. Random init is deterministic under random_state and immune.
    try:
        return _fit("spectral")
    except (TypeError, ValueError):
        return _fit("random")


def _hdbscan_labels(
    reduced: np.ndarray, config: PipelineConfig, *, min_cluster_size: int | None = None
) -> np.ndarray:
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size or config.hdbscan_min_cluster_size,
        min_samples=config.hdbscan_min_samples,
    )
    return np.asarray(clusterer.fit_predict(reduced))


def _labels_for(
    embeddings: np.ndarray, config: PipelineConfig, *, min_cluster_size: int | None = None
) -> np.ndarray:
    reduced = _umap_reduce(embeddings, config)
    return _hdbscan_labels(reduced, config, min_cluster_size=min_cluster_size)


def _build_communities(
    chunk_ids: list[str], labels: np.ndarray, *, prefix: str = "c"
) -> list[Community]:
    clustered_labels = sorted({int(label) for label in labels if label != _NOISE_LABEL})
    communities: list[Community] = []
    for index, label in enumerate(clustered_labels):
        members = [chunk_ids[i] for i in range(len(chunk_ids)) if int(labels[i]) == label]
        communities.append(
            Community(
                id=f"{prefix}{index}",
                member_chunk_ids=members,
                label=f"{prefix}{index}",
            )
        )
    noise_members = [
        chunk_ids[i] for i in range(len(chunk_ids)) if int(labels[i]) == _NOISE_LABEL
    ]
    if noise_members:
        communities.append(
            Community(
                id=f"{prefix}noise",
                member_chunk_ids=noise_members,
                label="noise",
                is_noise=True,
            )
        )
    return communities


def cluster_chunks(
    chunk_ids: list[str], embeddings: np.ndarray, config: PipelineConfig
) -> list[Community]:
    labels = _labels_for(embeddings, config)
    return _build_communities(chunk_ids, labels)


def _weight_of(community: Community, chunk_weights: dict[str, int]) -> int:
    return sum(chunk_weights[cid] for cid in community.member_chunk_ids)


def _split_community(
    community: Community,
    embeddings: np.ndarray,
    id_index: dict[str, int],
    config: PipelineConfig,
    max_size: int,
    chunk_weights: dict[str, int],
    *,
    prefix: str,
) -> list[Community]:
    member_ids = community.member_chunk_ids
    # Too few points to reduce/cluster (UMAP throws on <~4 samples); let the caller
    # pack this community by reading order instead.
    if len(member_ids) < 4:
        return [community]
    subset = embeddings[[id_index[cid] for cid in member_ids]]
    min_cluster_size = config.hdbscan_min_cluster_size
    try:
        labels = _labels_for(subset, config, min_cluster_size=min_cluster_size)
        distinct = {int(label) for label in labels if label != _NOISE_LABEL}
        while len(distinct) <= 1 and min_cluster_size > 2:
            min_cluster_size = max(2, min_cluster_size // 2)
            labels = _labels_for(subset, config, min_cluster_size=min_cluster_size)
            distinct = {int(label) for label in labels if label != _NOISE_LABEL}
    except (ValueError, TypeError):
        return [community]
    if len(distinct) <= 1:
        return [community]
    children = _build_communities(member_ids, labels, prefix=prefix)
    resolved: list[Community] = []
    for child in children:
        if child.is_noise or _weight_of(child, chunk_weights) <= max_size:
            resolved.append(child)
            continue
        resolved.extend(
            _split_community(
                child, embeddings, id_index, config, max_size, chunk_weights,
                prefix=f"{child.label}_",
            )
        )
    return resolved


def subcluster_to_budget(
    communities: list[Community],
    embeddings: np.ndarray,
    id_index: dict[str, int],
    config: PipelineConfig,
    max_size: int,
    *,
    chunk_weights: dict[str, int] | None = None,
) -> list[Community]:
    weights = chunk_weights or {
        cid: 1 for community in communities for cid in community.member_chunk_ids
    }
    result: list[Community] = []
    noise_chunk_ids: list[str] = []
    for community in communities:
        if community.is_noise:
            noise_chunk_ids.extend(community.member_chunk_ids)
            continue
        if _weight_of(community, weights) <= max_size:
            result.append(community)
            continue
        for child in _split_community(
            community, embeddings, id_index, config, max_size, weights,
            prefix=f"{community.label}_",
        ):
            if child.is_noise:
                noise_chunk_ids.extend(child.member_chunk_ids)
            else:
                result.append(child)
    relabeled = [
        community.model_copy(update={"id": f"c{index}", "label": f"c{index}"})
        for index, community in enumerate(result)
    ]
    if noise_chunk_ids:
        relabeled.append(
            Community(
                id="cnoise",
                member_chunk_ids=noise_chunk_ids,
                label="noise",
                is_noise=True,
            )
        )
    return relabeled


def stability(embeddings: np.ndarray, config: PipelineConfig, seeds: list[int]) -> dict:
    label_runs: list[np.ndarray] = []
    for seed in seeds:
        seeded = config.model_copy(update={"random_state": seed})
        label_runs.append(_labels_for(embeddings, seeded))
    ari_scores: list[float] = []
    nmi_scores: list[float] = []
    for i in range(len(label_runs)):
        for j in range(i + 1, len(label_runs)):
            mask = (label_runs[i] != _NOISE_LABEL) & (label_runs[j] != _NOISE_LABEL)
            if mask.sum() < 2:
                continue
            ari_scores.append(
                float(adjusted_rand_score(label_runs[i][mask], label_runs[j][mask]))
            )
            nmi_scores.append(
                float(
                    normalized_mutual_info_score(label_runs[i][mask], label_runs[j][mask])
                )
            )
    return {
        "seeds": seeds,
        "mean_ari": float(np.mean(ari_scores)) if ari_scores else float("nan"),
        "mean_nmi": float(np.mean(nmi_scores)) if nmi_scores else float("nan"),
        "ari_scores": ari_scores,
        "nmi_scores": nmi_scores,
        "cluster_counts": [
            len({int(label) for label in run if label != _NOISE_LABEL})
            for run in label_runs
        ],
    }
