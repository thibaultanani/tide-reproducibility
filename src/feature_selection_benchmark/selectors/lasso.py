"""L1-logistic embedded ranking using the common saga configuration."""

from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from feature_selection_benchmark.contracts import Candidate
from ._ranking import prefix_candidates, stable_descending_order


class LassoSelector:
    name = "lasso_logistic_l1"
    configuration = {
        "estimator": "LogisticRegression",
        "l1_ratio": 1.0,
        "C": 1.0,
        "solver": "saga",
        "max_iter": 10_000,
        "tol": 1e-4,
        "preprocessing": "StandardScaler fitted on Train only",
        "ranking": "absolute_standardized_coefficients",
        "random_state": 0,
    }

    def rank_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                **{
                    name: self.configuration[name]
                    for name in ("l1_ratio", "solver", "C", "max_iter", "tol", "random_state")
                }
            ),
        )
        model.fit(X, y)
        return stable_descending_order(np.abs(model[-1].coef_[0]))

    def candidates(self, X, y) -> list[Candidate]:
        return prefix_candidates(self.rank_features(X, y), selector=self.name)
