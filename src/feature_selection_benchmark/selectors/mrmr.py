"""Fast mRMR filter: ANOVA F-test relevance and Pearson redundancy."""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import f_classif

from feature_selection_benchmark.contracts import Candidate

from ._ranking import prefix_candidates


def _mrmr_order(relevance: np.ndarray, correlation: np.ndarray) -> np.ndarray:
    """Return the deterministic mRMR-difference order.

    At each step, the score of unselected feature ``j`` is its ANOVA F
    relevance, normalized by the largest F statistic on the pooled training data,
    minus its mean *absolute* Pearson correlation with already selected
    features. Both terms consequently lie in the interval [0, 1]. Absolute
    correlation treats positively and negatively correlated variables as
    redundant. Exact ties are resolved by index.
    """
    relevance = np.asarray(relevance, dtype=float)
    if relevance.ndim != 1:
        raise ValueError("Relevance must be a one-dimensional array.")
    feature_count = relevance.size
    if correlation.shape != (feature_count, feature_count):
        raise ValueError("Correlation matrix has an incompatible shape.")
    safe_relevance = np.where(np.isfinite(relevance) & (relevance > 0), relevance, 0.0)
    maximum_relevance = safe_relevance.max()
    normalized_relevance = (
        safe_relevance / maximum_relevance if maximum_relevance > 0 else safe_relevance
    )
    safe_correlation = np.where(np.isfinite(correlation), np.abs(correlation), 0.0)
    np.fill_diagonal(safe_correlation, 0.0)

    remaining = list(range(feature_count))
    selected: list[int] = []
    while remaining:
        if not selected:
            scores = {index: normalized_relevance[index] for index in remaining}
        else:
            scores = {
                index: normalized_relevance[index]
                - float(safe_correlation[index, selected].mean())
                for index in remaining
            }
        best = min(remaining, key=lambda index: (-scores[index], index))
        selected.append(best)
        remaining.remove(best)
    return np.asarray(selected, dtype=int)


class MRMRSelector:
    """mRMR-difference using normalized F-test relevance and Pearson redundancy."""

    name = "mrmr_f_test_pearson"

    def rank_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        variable = np.nanvar(X, axis=0) > 0.0
        relevance = np.zeros(X.shape[1], dtype=float)
        if np.any(variable):
            relevance[variable], _ = f_classif(X[:, variable], y)
        correlation = np.zeros((X.shape[1], X.shape[1]), dtype=float)
        if np.sum(variable) > 1:
            correlation[np.ix_(variable, variable)] = np.corrcoef(
                X[:, variable], rowvar=False
            )
        return _mrmr_order(relevance, correlation)

    def candidates(self, X: np.ndarray, y: np.ndarray) -> list[Candidate]:
        return prefix_candidates(self.rank_features(X, y), selector=self.name)
