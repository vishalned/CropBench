"""
Simple linear trend baseline for yield.

Fits a 1D linear model y = a + b * year using harvest years and yields.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from loguru import logger


class YieldLinearTrendBaseline:
    """
    Linear trend baseline for yield regression.

    This model ignores time-series features and uses only the harvest year
    (or any 1D time index supplied by the caller) to fit a linear regression:

        y ≈ a + b * year

    Fit on train years/targets, then predict for given years.
    """

    def __init__(self, **kwargs) -> None:
        # kwargs are ignored
        self._coef: Optional[float] = None
        self._intercept: Optional[float] = None
        logger.debug("Initialized YieldLinearTrendBaseline()")

    def fit(self, years: np.ndarray, y: np.ndarray) -> "YieldLinearTrendBaseline":
        """
        Args:
            years: 1D array of shape (N,) with harvest years (or time index).
            y: 1D array of shape (N,) with yield values.
        """
        years = np.asarray(years, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        logger.debug(
            "YieldLinearTrendBaseline.fit called with years.shape={}, y.shape={}",
            years.shape,
            y.shape,
        )
        if years.shape[0] != y.shape[0]:
            raise ValueError(
                f"years and y must have same length, got {years.shape[0]} vs {y.shape[0]}"
            )

        # Simple least-squares fit of y = a + b * x
        x = years
        x_mean = x.mean()
        y_mean = y.mean()
        denom = np.sum((x - x_mean) ** 2)
        if denom <= 0:
            # Degenerate case: all years identical; predict mean yield
            self._coef = 0.0
            self._intercept = float(y_mean)
            return self

        b = np.sum((x - x_mean) * (y - y_mean)) / denom
        a = y_mean - b * x_mean
        self._coef = float(b)
        self._intercept = float(a)
        return self

    def predict(self, years: np.ndarray) -> np.ndarray:
        """
        Predict yield from years.

        Args:
            years: 1D array of shape (N,) with harvest years (or time index).
        """
        if self._coef is None or self._intercept is None:
            raise RuntimeError("Model not fitted. Call fit(years, y) first.")
        years = np.asarray(years, dtype=np.float64).ravel()
        logger.debug(
            "YieldLinearTrendBaseline.predict called with years.shape={}", years.shape
        )
        return self._intercept + self._coef * years
