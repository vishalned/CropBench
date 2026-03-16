"""
Random Forest baseline for time-series crop data.

Treats the time series as a flat feature vector (T * F) per sample.
Use for classification (crop type) or regression (yield / DOY).
"""

from __future__ import annotations

from typing import Union, List, Optional

import numpy as np
from loguru import logger

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.base import BaseEstimator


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
        logger.debug(
            "Initialized RandomForestBaseline(num_classes={}, n_estimators={}, max_depth={})",
            num_classes,
            n_estimators,
            max_depth,
        )

    def fit(
        self,
        X: Union[np.ndarray, List[np.ndarray]],
        y: np.ndarray,
    ) -> "RandomForestBaseline":
        """
        Fit the forest.

        X: (N, D) matrix or array-like of samples.
        y: (N,) labels (int for classification, float for regression).
        """
        X = np.asarray(X, dtype=np.float32)

        y = np.asarray(y).ravel()
        logger.debug(
            "RandomForestBaseline.fit called with X.shape={}, y.shape={}",
            X.shape,
            y.shape,
        )
        self._clf.fit(X, y)
        return self

    def predict(self, X: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """Predict labels or values. X: (N, D) matrix or (D,) single sample."""
        X = np.asarray(X, dtype=np.float32)

        logger.debug("RandomForestBaseline.predict called with X.shape={}", X.shape)
        return self._clf.predict(X)
