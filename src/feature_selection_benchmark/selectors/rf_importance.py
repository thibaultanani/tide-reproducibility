"""Random-Forest embedded importance ranking for the GNB benchmark."""

from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from feature_selection_benchmark.contracts import Candidate
from ._ranking import prefix_candidates, stable_descending_order


class RandomForestImportanceSelector:
    name = "random_forest_importance"
    configuration = {
        "n_estimators": 200,
        "criterion": "gini",
        "max_features": "sqrt",
        "min_samples_leaf": 5,
        "max_depth": None,
        "bootstrap": True,
        "class_weight": "balanced",
        "importance": "gini_impurity",
        "random_state": 0,
        "n_jobs": 1,
    }

    def rank_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        model = RandomForestClassifier(
            **{
                key: value
                for key, value in self.configuration.items()
                if key not in {"importance"}
            }
        )
        model.fit(X, y)
        return stable_descending_order(model.feature_importances_)

    def candidates(self, X, y) -> list[Candidate]:
        return prefix_candidates(self.rank_features(X, y), selector=self.name)
