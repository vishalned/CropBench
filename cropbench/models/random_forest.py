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
        max_samples: Optional[Union[int, float]] = 50000,
        n_jobs: int = -1,
        **kwargs,
    ):
        self.num_classes = num_classes
        self._is_regression = num_classes == 1
        
        rf_kwargs = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "random_state": random_state,
            "n_jobs": n_jobs,
            **kwargs,
        }
        if max_samples is not None:
            rf_kwargs["max_samples"] = max_samples
            rf_kwargs["bootstrap"] = True

        self._clf = (
            RandomForestRegressor(**rf_kwargs)
            if self._is_regression
            else RandomForestClassifier(**rf_kwargs)
        )
        logger.debug(
            "Initialized RandomForestBaseline(num_classes={}, n_estimators={}, max_depth={}, max_samples={}, n_jobs={})",
            num_classes,
            n_estimators,
            max_depth,
            max_samples,
            n_jobs,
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
        # Ensure max_samples doesn't exceed dataset size
        if hasattr(self._clf, "max_samples") and self._clf.max_samples is not None:
            if isinstance(self._clf.max_samples, int) and self._clf.max_samples > X.shape[0]:
                self._clf.set_params(max_samples=X.shape[0])

        self._clf.fit(X, y)
        return self

    def predict(self, X: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """Predict labels or values. X: (N, D) matrix or (D,) single sample."""
        X = np.asarray(X, dtype=np.float32)

        logger.debug("RandomForestBaseline.predict called with X.shape={}", X.shape)
        return self._clf.predict(X)
