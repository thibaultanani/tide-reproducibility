"""Univariate ANOVA F-test ranking filter."""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import f_classif

from feature_selection_benchmark.contracts import Candidate

from ._ranking import prefix_candidates, stable_descending_order


class AnovaSelector:
    """Rank features by ANOVA F statistic fitted on pooled training data only."""

    name = "anova_f_test"

    def rank_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Avoid sklearn warnings/NaNs for variables that are constant in a
        # particular training fold. They are deterministically ranked last.
        scores = np.full(X.shape[1], -np.inf, dtype=float)
        variable = np.nanvar(X, axis=0) > 0.0
        if np.any(variable):
            scores[variable], _ = f_classif(X[:, variable], y)
        return stable_descending_order(scores)

    def candidates(self, X: np.ndarray, y: np.ndarray) -> list[Candidate]:
        return prefix_candidates(self.rank_features(X, y), selector=self.name)
