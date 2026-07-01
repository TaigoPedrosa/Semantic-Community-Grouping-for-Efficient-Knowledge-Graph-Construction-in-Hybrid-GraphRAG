from __future__ import annotations

import numpy as np
from sklearn.metrics import silhouette_score

from scg.engine.types import Community


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


def cohesion_report(
    communities: list[Community],
    embeddings: np.ndarray,
    id_index: dict[str, int],
) -> dict:
    clustered = [c for c in communities if not c.is_noise]
    rows: list[int] = []
    labels: list[int] = []
    centroids: list[np.ndarray] = []
    intra: list[float] = []
    for label, community in enumerate(clustered):
        member_rows = [id_index[cid] for cid in community.member_chunk_ids]
        rows.extend(member_rows)
        labels.extend([label] * len(member_rows))
        unit = _normalize(embeddings[member_rows])
        centroids.append(unit.mean(axis=0))
        if len(member_rows) > 1:
            sims = unit @ unit.T
            upper = sims[np.triu_indices(len(member_rows), k=1)]
            intra.append(float(upper.mean()))

    centroid_units = _normalize(np.asarray(centroids))
    inter_sims = centroid_units @ centroid_units.T
    inter = (
        float(inter_sims[np.triu_indices(len(clustered), k=1)].mean())
        if len(clustered) > 1
        else float("nan")
    )
    n_unique = len(set(labels))
    silhouette = (
        float(silhouette_score(embeddings[rows], labels, metric="cosine"))
        if 1 < n_unique < len(rows)
        else float("nan")
    )
    return {
        "n_communities": len(clustered),
        "silhouette": silhouette,
        "mean_intra_cosine": float(np.mean(intra)) if intra else float("nan"),
        "mean_inter_cosine": inter,
        "separation_margin": (float(np.mean(intra)) - inter) if intra else float("nan"),
    }
