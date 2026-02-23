"""
Simple GDD (Growing Degree Day) baseline for phenology.

This model does not learn parameters; it uses a fixed base temperature and
GDD threshold to predict the day-of-year (or index) when the threshold is
first exceeded.

Intended for preprocessed daily phenology time series where one feature is
temperature.
"""

from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
from loguru import logger


class PhenologyGDDBaseline:
    """
    Growing Degree Day baseline for phenology regression (e.g. DOY of a stage).

    Given daily temperatures T(t) and a base temperature T_base, we compute:

        GDD(t) = sum_{s <= t} max(T(s) - T_base, 0)

    Prediction is the first index t such that GDD(t) >= threshold
    (or the last day if the threshold is never reached).

    This is a *parameter-free* (or hyperparameter-only) baseline; fit() is a no-op.
    """

    def __init__(
        self,
        base_temp: float = 0.0,
        threshold: float = 1000.0,
        temp_feature_index: int = 0,
    ):
        """
        Args:
            base_temp: base temperature T_base for GDD computation.
            threshold: cumulative GDD threshold to define the predicted stage date.
            temp_feature_index: index of the temperature feature in x if x has shape (T, F).
        """
        self.base_temp = base_temp
        self.threshold = threshold
        self.temp_feature_index = temp_feature_index
        logger.debug(
            "Initialized PhenologyGDDBaseline(base_temp={}, threshold={}, temp_feature_index={})",
            base_temp,
            threshold,
            temp_feature_index,
        )

    def fit(
        self,
        X: Union[np.ndarray, List[np.ndarray]],
        y: Optional[np.ndarray] = None,
    ) -> "PhenologyGDDBaseline":
        """
        No-op fit; included for sklearn-like API compatibility.

        X is expected to be (N, T) of temperatures or (N, T, F) with temperature
        at temp_feature_index.
        """
        logger.debug("PhenologyGDDBaseline.fit called (no-op), X type={}", type(X))
        return self

    def _predict_single(self, x: np.ndarray) -> int:
        """
        x: (T,) temperatures, or (T, F) with temperature at temp_feature_index.
        Returns: integer index t (0-based) when threshold is first reached.
        """
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x[:, self.temp_feature_index]
        temps = x.astype(np.float32)
        gdd_daily = np.maximum(temps - self.base_temp, 0.0)
        gdd_cum = np.cumsum(gdd_daily)
        idx = np.searchsorted(gdd_cum, self.threshold, side="left")
        if idx >= len(gdd_cum):
            idx = len(gdd_cum) - 1
        return int(idx)

    def predict(self, X: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """
        Predict stage index per sample.

        X: (N, T) or (N, T, F) or list of (T,) / (T, F).
        Returns: (N,) integer indices.
        """
        if isinstance(X, list):
            logger.debug("PhenologyGDDBaseline.predict called with list of length={}", len(X))
            preds = [self._predict_single(x) for x in X]
            return np.asarray(preds, dtype=np.int64)

        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            # (T,) or (T, F) -> (1, ...)
            if X.shape[0] != 0 and X.shape[1:] != ():
                X = X[np.newaxis, ...]
        if X.ndim == 3:
            # (N, T, F)
            return np.asarray([self._predict_single(x_i) for x_i in X], dtype=np.int64)
        elif X.ndim == 2:
            # (N, T) temperatures only
            logger.debug("PhenologyGDDBaseline.predict called with X.shape={}", X.shape)
            return np.asarray([self._predict_single(x_i) for x_i in X], dtype=np.int64)
        else:
            raise ValueError("X must be (N, T), (N, T, F), or list of (T,) / (T, F).")

