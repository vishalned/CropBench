"""
TabPFN baseline model wrapper for CropBench.
Supports TabPFN 2.0+ (TabPFNClassifier and TabPFNRegressor).
"""

from __future__ import annotations

from typing import Union, List, Optional, Any
import numpy as np
from loguru import logger

from tabpfn import TabPFNClassifier, TabPFNRegressor


class TabPFNBaseline:
    """
    TabPFN baseline model that flattens (T, F) time series to (T*F,) per sample.
    Supports classification and regression.
    """

    def __init__(
        self,
        num_classes: int = 1,
        device: str = "cpu",
        random_state: Optional[int] = None,
        **kwargs,
    ):
        self.num_classes = num_classes
        self._is_regression = num_classes == 1
        self.device = device
        self.random_state = random_state

        if self._is_regression:
            self._clf = TabPFNRegressor(
                device=device,
                random_state=random_state,
                **kwargs,
            )
        else:
            self._clf = TabPFNClassifier(
                device=device,
                random_state=random_state,
                **kwargs,
            )
        logger.debug(
            "Initialized TabPFNBaseline(num_classes={}, device={}, random_state={})",
            num_classes,
            device,
            random_state,
        )

    def fit(
        self,
        X: Union[np.ndarray, List[np.ndarray]],
        y: np.ndarray,
    ) -> "TabPFNBaseline":
        """
        Fit the TabPFN model.
        X: (N, D) matrix of flattened samples.
        y: (N,) labels/targets.
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).ravel()
        logger.debug(
            "TabPFNBaseline.fit called with X.shape={}, y.shape={}",
            X.shape,
            y.shape,
        )
        self._clf.fit(X, y)
        return self

    def predict(self, X: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """
        Predict targets or classes.
        X: (N, D) matrix of flattened samples.
        """
        X = np.asarray(X, dtype=np.float32)
        logger.debug("TabPFNBaseline.predict called with X.shape={}", X.shape)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self._clf.predict(X)

    def predict_proba(self, X: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """
        Predict class probabilities (only classification).
        X: (N, D) matrix of flattened samples.
        """
        if self._is_regression:
            raise AttributeError("predict_proba is not available for regression tasks.")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self._clf.predict_proba(X)
