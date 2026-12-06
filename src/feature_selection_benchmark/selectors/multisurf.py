"""Project-owned MultiSURF implementation for continuous binary data."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from feature_selection_benchmark.contracts import Candidate

from ._ranking import prefix_candidates, stable_descending_order


def multisurf_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute MultiSURF scores without third-party feature-selection packages.

    This implements the continuous, binary-outcome MultiSURF variant used by
    this panel. Features are min-max normalized for Manhattan distances and
    for the Relief difference function. For each target observation, its near
    radius is the mean distance to all other observations minus half of that
    distance distribution's standard deviation. Near observations from the
    same class decrease a feature score; near observations from the other
    class increase it. Each hit and miss contribution is normalized by its
    available count and by the total number of observations.

    Missing and non-finite values are rejected deliberately: generated v1
    data are finite, and silently choosing an imputation policy would change
    the scientific method.
    """
    features = np.asarray(X, dtype=float)
    labels = np.asarray(y)
    if features.ndim != 2:
        raise ValueError("X must be a two-dimensional feature matrix.")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError("y must be one-dimensional and aligned with X.")
    if features.shape[0] < 3:
        raise ValueError("MultiSURF requires at least three observations.")
    if np.unique(labels).size != 2:
        raise ValueError("This MultiSURF implementation requires a binary outcome.")
    if not np.isfinite(features).all():
        raise ValueError(
            "MultiSURF does not accept missing or non-finite feature values."
        )

    minimum = features.min(axis=0)
    span = features.max(axis=0) - minimum
    safe_span = np.where(span > 0, span, 1.0)
    normalized = (features - minimum) / safe_span
    normalized[:, span == 0] = 0.0
    observation_count, feature_count = normalized.shape
    scores = np.zeros(feature_count, dtype=float)
    # Process a bounded number of distance rows at a time. This keeps memory
    # O(n * chunk_size) rather than materializing the full n-by-n matrix, which
    # matters for the n≈10,000 tasks and parallel benchmark workers.
    chunk_size = max(1, min(128, 1_000_000 // observation_count))
    for start in range(0, observation_count, chunk_size):
        stop = min(start + chunk_size, observation_count)
        distance_block = cdist(normalized[start:stop], normalized, metric="cityblock")
        for offset, row in enumerate(distance_block):
            index = start + offset
            without_self = np.ones(observation_count, dtype=bool)
            without_self[index] = False
            other_distances = row[without_self]
            radius = other_distances.mean() - other_distances.std() / 2.0
            near = without_self & (row < radius)
            hits = near & (labels == labels[index])
            misses = near & ~hits
            differences = np.abs(normalized[near] - normalized[index])
            if hits.any():
                scores -= (
                    differences[labels[near] == labels[index]].mean(axis=0)
                    / observation_count
                )
            if misses.any():
                scores += (
                    differences[labels[near] != labels[index]].mean(axis=0)
                    / observation_count
                )
    return scores


class MultiSURFSelector:
    """Rank pooled training features with the project-owned MultiSURF implementation."""

    name = "multisurf"

    def rank_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return stable_descending_order(multisurf_scores(X, y))

    def candidates(self, X: np.ndarray, y: np.ndarray) -> list[Candidate]:
        return prefix_candidates(self.rank_features(X, y), selector=self.name)
