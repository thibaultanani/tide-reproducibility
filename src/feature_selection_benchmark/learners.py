"""The four fixed downstream classifiers used by all configurations."""

from __future__ import annotations

import hashlib
import warnings

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


class SafeGaussianNB(GaussianNB):
    """GaussianNB with a positive variance floor for constant fold features."""

    def __init__(self, *, var_smoothing: float = 1e-9, variance_floor: float = 1e-9):
        super().__init__(priors=None, var_smoothing=var_smoothing)
        self.variance_floor = variance_floor

    def fit(self, X, y, sample_weight=None):
        fitted = super().fit(X, y, sample_weight=sample_weight)
        self.var_ = self.var_.clip(min=self.variance_floor)
        return fitted


class SafeNearestCentroid(NearestCentroid):
    """NearestCentroid with a deterministic fallback for constant subsets."""

    def __init__(
        self,
        *,
        metric: str = "euclidean",
        shrink_threshold=None,
        priors: str = "uniform",
    ):
        super().__init__(
            metric=metric, shrink_threshold=shrink_threshold, priors=priors
        )

    def fit(self, X, y):
        X_array = X.toarray() if hasattr(X, "toarray") else X
        if np.all(np.ptp(X_array, axis=0) == 0):
            self.classes_ = np.unique(y)
            self.n_features_in_ = X_array.shape[1]
            self.centroids_ = np.repeat(X_array[:1], len(self.classes_), axis=0)
            self._constant_subset = True
            return self
        self._constant_subset = False
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="self.within_class_std_dev_ has at least 1 zero standard deviation.*",
                category=UserWarning,
            )
            return super().fit(X, y)

    def predict(self, X):
        if getattr(self, "_constant_subset", False):
            return np.full(X.shape[0], self.classes_[0], dtype=self.classes_.dtype)
        return super().predict(X)


def stable_seed(*parts: str) -> int:
    # Pair the alpha=0 Ridge sensitivity run with the regularized Ridge
    # search trajectory wherever selectors key their RNG by learner name.
    if parts and parts[-1] == "ridge_classifier_balanced_alpha0":
        parts = (*parts[:-1], "ridge_classifier_balanced")
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def build_learner(name: str, *, dataset_id: str):
    if name == "ridge_classifier_balanced_alpha0":
        return make_pipeline(
            StandardScaler(),
            RidgeClassifier(alpha=0.0, class_weight="balanced", solver="svd"),
        )
    if name == "decision_tree_balanced_regularized":
        return DecisionTreeClassifier(
            criterion="gini",
            splitter="best",
            max_depth=5,
            min_samples_split=2,
            min_samples_leaf=5,
            max_features=None,
            class_weight="balanced",
            random_state=stable_seed("decision_tree_balanced_regularized", dataset_id),
        )
    if name == "gaussian_nb":
        # Scaling makes the fixed variance floor meaningful across datasets;
        # the floor only changes degenerate features that are constant in an
        # individual training fold.
        return make_pipeline(
            StandardScaler(),
            SafeGaussianNB(var_smoothing=1e-9, variance_floor=1e-9),
        )
    if name == "nearest_centroid":
        return make_pipeline(
            StandardScaler(),
            SafeNearestCentroid(
                metric="euclidean", shrink_threshold=None, priors="uniform"
            ),
        )
    raise ValueError(f"Unknown benchmark learner: {name!r}")
