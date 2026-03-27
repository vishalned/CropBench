"""
Mean (constant) baseline for phenology regression.

Predicts the training-set mean target (e.g. DOY) for every test sample.
Ignores input sequences.
"""

from __future__ import annotations

from typing import List, Union

import numpy as np
from loguru import logger


class PhenologyMeanBaseline:
    """
    Naive mean predictor: fit stores mean(y_train); predict returns that value
    for each sample in the batch.
    """

    def __init__(self, **kwargs) -> None:
        self._mean: float | None = None
        logger.debug("Initialized PhenologyMeanBaseline()")

    def fit(
        self, X: Union[np.ndarray, List[np.ndarray]], y: np.ndarray
    ) -> "PhenologyMeanBaseline":
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if y_arr.size == 0:
            raise ValueError("PhenologyMeanBaseline.fit requires non-empty y.")
        self._mean = float(np.mean(y_arr))
        logger.info(
            "Phenology mean baseline: fitted train mean = {:.4f} (n={})",
            self._mean,
            y_arr.size,
        )
        return self

    def predict(self, X: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        if self._mean is None:
            raise ValueError("Model must be fit() before prediction.")
        n = len(X)
        return np.full(n, self._mean, dtype=np.float64)
