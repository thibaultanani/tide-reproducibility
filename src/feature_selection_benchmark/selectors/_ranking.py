"""Shared conversion from a complete feature ranking to top-k candidates."""

from __future__ import annotations

import numpy as np

from feature_selection_benchmark.contracts import Candidate


def stable_descending_order(scores: np.ndarray) -> np.ndarray:
    """Rank high scores first and resolve every tie by original feature index."""
    score_array = np.asarray(scores, dtype=float)
    safe_scores = np.where(np.isfinite(score_array), score_array, -np.inf)
    return np.lexsort((np.arange(score_array.size), -safe_scores))


def prefix_candidates(ranking: np.ndarray, *, selector: str) -> list[Candidate]:
    """Return all non-empty top-k subsets from a full ranking."""
    if ranking.ndim != 1 or ranking.size == 0:
        raise ValueError("A ranking must contain at least one feature.")
    return [
        Candidate(
            indices=tuple(int(index) for index in ranking[:cardinality]),
            metadata={
                "selector": selector,
                "candidate_type": "ranking_prefix",
                "rank": cardinality,
            },
        )
        for cardinality in range(1, ranking.size + 1)
    ]
