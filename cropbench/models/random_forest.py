"""
Random Forest baseline for time-series crop data.

Treats the time series as a flat feature vector (T * F) per sample.
Use for classification (crop type) or regression (yield / DOY).
"""

from __future__ import annotations

from typing import Union, List, Optional

import numpy as np

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.base import BaseEstimator


def _flatten_time_series(X: np.ndarray) -> np.ndarray:
    """(N, T, F) -> (N, T*F) or (T, F) -> (1, T*F)."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        X = X[np.newaxis, ...]
    N, T, F = X.shape
    return X.reshape(N, -1)


class RandomForestBaseline:
    """
    Random Forest baseline that flattens (T, F) time series to (T*F,) per sample.

    Use for classification (num_classes > 1) or regression (num_classes == 1).
    Requires sklearn.
    """

    def __init__(
        self,
        num_classes: int = 1,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        random_state: Optional[int] = None,
        **kwargs,
    ):
        self.num_classes = num_classes
        self._is_regression = num_classes == 1
        self._clf = (
            RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                **kwargs,
            )
            if self._is_regression
            else RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                **kwargs,
            )
        )

    def fit(
        self,
        X: Union[np.ndarray, List[np.ndarray]],
        y: np.ndarray,
    ) -> "RandomForestBaseline":
        """
        Fit the forest.

        X: (N, T, F) or list of (T_i, F) arrays. Flattened to (N, T*F) or padded to max T.
        y: (N,) labels (int for classification, float for regression).
        """
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[np.newaxis, ...]
        if X.ndim != 3:
            raise ValueError("X must be (N, T, F) or list of (T, F).")
        X_flat = _flatten_time_series(X)
        y = np.asarray(y).ravel()
        self._clf.fit(X_flat, y)
        return self

    def predict(self, X: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """Predict labels or values. X: (N, T, F) or (T, F)."""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[np.newaxis, ...]
        X_flat = _flatten_time_series(X)
        return self._clf.predict(X_flat)
