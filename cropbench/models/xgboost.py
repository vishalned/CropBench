"""
XGBoost baseline for time-series crop data.

Flattens (T, F) time series into (T*F,) per sample and trains an
XGBoost regressor or classifier.
"""

from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
from loguru import logger

from xgboost import XGBClassifier, XGBRegressor


def _flatten_time_series(X: np.ndarray) -> np.ndarray:
    """(N, T, F) -> (N, T*F) or (T, F) -> (1, T*F)."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        X = X[np.newaxis, ...]
    N, T, F = X.shape
    return X.reshape(N, -1)


class XGBoostBaseline:
    """
    XGBoost baseline that flattens (T, F) time series to (T*F,) per sample.

    Use for classification (num_classes > 1) or regression (num_classes == 1).
    Requires xgboost to be installed.
    """

    def __init__(
        self,
        num_classes: int = 1,
        random_state: Optional[int] = None,
        **kwargs,
    ):
        self.num_classes = num_classes
        self._is_regression = num_classes == 1
        if self._is_regression:
            self._model = XGBRegressor(
                n_estimators=kwargs.pop("n_estimators", 200),
                max_depth=kwargs.pop("max_depth", 6),
                learning_rate=kwargs.pop("learning_rate", 0.05),
                subsample=kwargs.pop("subsample", 0.8),
                colsample_bytree=kwargs.pop("colsample_bytree", 0.8),
                objective=kwargs.pop("objective", "reg:squarederror"),
                random_state=random_state,
                **kwargs,
            )
        else:
            self._model = XGBClassifier(
                n_estimators=kwargs.pop("n_estimators", 300),
                max_depth=kwargs.pop("max_depth", 6),
                learning_rate=kwargs.pop("learning_rate", 0.05),
                subsample=kwargs.pop("subsample", 0.8),
                colsample_bytree=kwargs.pop("colsample_bytree", 0.8),
                objective=kwargs.pop("objective", "multi:softprob"),
                num_class=num_classes,
                random_state=random_state,
                **kwargs,
            )
        logger.debug(
            "Initialized XGBoostBaseline(num_classes={}, is_regression={}, random_state={})",
            num_classes,
            self._is_regression,
            random_state,
        )

    def fit(
        self,
        X: Union[np.ndarray, List[np.ndarray]],
        y: np.ndarray,
    ) -> "XGBoostBaseline":
        """
        Fit the XGBoost model.

        X: (N, D) matrix or array-like of samples.
        y: (N,) labels (int for classification, float for regression).
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).ravel()
        logger.debug(
            "XGBoostBaseline.fit called with X.shape={}, y.shape={}",
            X.shape,
            y.shape,
        )
        X_flat = X.reshape(X.shape[0], -1)
        y = np.asarray(y).ravel()
        self._model.fit(X_flat, y)
        return self

    def predict(self, X: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """Predict labels or values. X: (N, D) matrix or (D,) single sample."""
        X = np.asarray(X, dtype=np.float32)
        logger.debug("XGBoostBaseline.predict called with X.shape={}", X.shape)
        X_flat = X.reshape(X.shape[0], -1) if X.ndim > 1 else X.reshape(1, -1)
        return self._model.predict(X_flat)

