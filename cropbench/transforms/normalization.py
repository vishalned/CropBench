"""
Feature normalization for time-series and tabular data.

Provides a reusable normalizer that:
- Computes per-feature mean and std on the training split.
- Applies (x - mean) / (std + eps) consistently at train/val/test time.
- Supports masking padded time steps (e.g. for YieldMappingDataset) when fitting.
"""

from __future__ import annotations

from typing import Union, List, Optional, Tuple
from pathlib import Path
import numpy as np
import torch
from loguru import logger

# Default epsilon to avoid division by zero
DEFAULT_EPS = 1e-8


class TimeSeriesFeatureNormalizer:
    """
    Per-feature mean/std normalizer for time-series data of shape (..., F).

    Fits on (N, T, F) or a list of (T, F) tensors, optionally with masking
    so that padded positions (e.g. trailing zeros) are excluded when
    computing statistics. Use this for PhenologyTimeSeriesDataset,
    YieldMappingDataset, BreizhCropDataset, and similarly for flattened
    temporal views of CYBenchYieldDataset.

    Example:
        normalizer = TimeSeriesFeatureNormalizer(eps=1e-8)
        normalizer.fit(X_train, seq_lengths=train_seq_lengths)  # X_train: (N, T, F)
        X_val_norm = normalizer.transform(X_val)
    """

    def __init__(self, eps: float = DEFAULT_EPS):
        self.eps = eps
        self._mean: Optional[np.ndarray] = None  # shape (F,)
        self._std: Optional[np.ndarray] = None   # shape (F,)
        self._fitted = False

    def fit(
        self,
        X: Union[np.ndarray, torch.Tensor, List[Union[np.ndarray, torch.Tensor]]],
        mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
        seq_lengths: Optional[Union[np.ndarray, torch.Tensor, List[int]]] = None,
    ) -> "TimeSeriesFeatureNormalizer":
        """
        Compute per-feature mean and std over all valid time steps and samples.

        Args:
            X: Time-series data, either:
                - (N, T, F) array/tensor, or
                - list of (T_i, F) array/tensors (variable length).
            mask: Optional boolean mask of shape (N, T). True = valid, False = ignore.
                  Only used when X is (N, T, F). Cannot be used with seq_lengths.
            seq_lengths: Optional 1D array of length N: for each sample, number of
                         valid time steps (positions 0..seq_lengths[i]-1 are valid).
                         Only used when X is (N, T, F). Cannot be used with mask.

        Returns:
            self (for chaining).
        """
        if mask is not None and seq_lengths is not None:
            raise ValueError("Provide only one of mask or seq_lengths.")

        # Convert to numpy and collect a single (total_valid, F) array
        if isinstance(X, list):
            # List of (T_i, F)
            chunks = []
            for t in X:
                if isinstance(t, torch.Tensor):
                    t = t.numpy()
                t = np.asarray(t, dtype=np.float64)
                if t.ndim == 1:
                    t = t[np.newaxis, :]
                chunks.append(t)
            if not chunks:
                raise ValueError("Empty list of samples in fit.")
            data = np.concatenate(chunks, axis=0)  # (sum(T_i), F)
        else:
            if isinstance(X, torch.Tensor):
                X = X.numpy()
            X = np.asarray(X, dtype=np.float64)
            if X.ndim == 2:
                # (T, F) single sample
                data = X
            elif X.ndim == 3:
                # (N, T, F)
                N, T, F = X.shape
                if seq_lengths is not None:
                    seq_lengths = np.asarray(seq_lengths).ravel()
                    if len(seq_lengths) != N:
                        raise ValueError(
                            f"seq_lengths length {len(seq_lengths)} != number of samples {N}"
                        )
                    chunks = [
                        X[i, : int(seq_lengths[i]), :]
                        for i in range(N)
                        if int(seq_lengths[i]) > 0
                    ]
                    if not chunks:
                        raise ValueError("No valid time steps after applying seq_lengths.")
                    data = np.concatenate(chunks, axis=0)
                elif mask is not None:
                    if isinstance(mask, torch.Tensor):
                        mask = mask.numpy()
                    mask = np.asarray(mask, dtype=bool)
                    if mask.shape != (N, T):
                        raise ValueError(f"mask shape {mask.shape} != (N, T) ({N}, {T})")
                    data = X[mask]  # (num_valid, F)
                else:
                    data = X.reshape(-1, X.shape[-1])
            else:
                raise ValueError(
                    f"X must be (N, T, F), (T, F), or list of (T, F); got shape {getattr(X, 'shape', '?')}"
                )

        # Per-feature stats over the last axis
        self._mean = np.nanmean(data, axis=0)
        std = np.nanstd(data, axis=0)
        self._std = np.where(std > 0, std, 1.0)  # avoid 0 std
        self._fitted = True
        logger.debug(
            "Fitted TimeSeriesFeatureNormalizer: F={} features.", self._mean.shape[0]
        )
        return self

    def transform(
        self,
        X: Union[np.ndarray, torch.Tensor],
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Apply normalization: (X - mean) / (std + eps).

        X can be (T, F), (N, T, F), or any shape (..., F). Mean/std are
        applied on the last axis. Returns the same type (numpy or torch) as input.
        """
        if not self._fitted:
            raise RuntimeError("Normalizer not fitted. Call fit() first.")
        mean = self._mean
        std = self._std
        is_torch = isinstance(X, torch.Tensor)
        if is_torch:
            device = X.device
            mean = torch.from_numpy(mean).to(device=device, dtype=X.dtype)
            std = torch.from_numpy(std).to(device=device, dtype=X.dtype)
            return (X - mean) / (std + self.eps)
        else:
            X = np.asarray(X, dtype=np.float64)
            return (X - mean) / (std + self.eps)

    def fit_transform(
        self,
        X: Union[np.ndarray, torch.Tensor, List[Union[np.ndarray, torch.Tensor]]],
        mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
        seq_lengths: Optional[Union[np.ndarray, torch.Tensor, List[int]]] = None,
    ) -> Union[np.ndarray, torch.Tensor]:
        """Fit on X then return normalized X. X must be a single array/tensor for return."""
        self.fit(X, mask=mask, seq_lengths=seq_lengths)
        if isinstance(X, list):
            # Return normalized concatenation as (total_steps, F) for consistency
            chunks = [self.transform(t) for t in X]
            if isinstance(X[0], torch.Tensor):
                return torch.cat([c if c.dim() > 1 else c.unsqueeze(0) for c in chunks], dim=0)
            return np.concatenate([np.atleast_2d(c) for c in chunks], axis=0)
        return self.transform(X)

    @property
    def mean_(self) -> np.ndarray:
        """Fitted mean, shape (F,)."""
        if not self._fitted:
            raise RuntimeError("Normalizer not fitted.")
        return self._mean

    @property
    def std_(self) -> np.ndarray:
        """Fitted std, shape (F,)."""
        if not self._fitted:
            raise RuntimeError("Normalizer not fitted.")
        return self._std

    def get_state(self) -> dict:
        """Return state for serialization (e.g. save for inference)."""
        return {
            "mean": self._mean.copy() if self._mean is not None else None,
            "std": self._std.copy() if self._std is not None else None,
            "eps": self.eps,
            "fitted": self._fitted,
        }

    def set_state(self, state: dict) -> "TimeSeriesFeatureNormalizer":
        """Restore state from get_state()."""
        self._mean = state.get("mean")
        self._std = state.get("std")
        self.eps = state.get("eps", DEFAULT_EPS)
        self._fitted = state.get("fitted", False)
        return self

    def save(self, path: Union[str, Path]) -> None:
        """
        Save normalizer statistics to disk (npz file).

        Args:
            path: File path to save to (e.g. /data/.../normalizer_stats.npz).
        """
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted normalizer.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            mean=self._mean,
            std=self._std,
            eps=self.eps,
        )
        logger.debug("Saved normalizer statistics to '{}'.", path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TimeSeriesFeatureNormalizer":
        """
        Load normalizer statistics from disk (created by `save`).
        """
        path = Path(path)
        logger.debug("Loading normalizer statistics from '{}'.", path)
        data = np.load(path, allow_pickle=False)
        mean = data["mean"]
        std = data["std"]
        eps = float(data.get("eps", DEFAULT_EPS))
        norm = cls(eps=eps)
        norm._mean = mean
        norm._std = std
        norm._fitted = True
        return norm


def fit_normalizer_from_dataset(
    dataset,
    normalizer: Optional[TimeSeriesFeatureNormalizer] = None,
    max_samples: Optional[int] = None,
    seq_length_key: str = "seq_length",
    cache_path: Optional[Union[str, Path]] = None,
) -> TimeSeriesFeatureNormalizer:
    """
    Fit a TimeSeriesFeatureNormalizer by iterating over a dataset.

    The dataset must return (x, y, extras) with x a tensor of shape (T, F).
    If extras contains `seq_length_key` (e.g. "seq_length"), it is used to
    mask padded positions when fitting (for YieldMapping-style data).

    Args:
        dataset: Any dataset with __len__ and __getitem__ returning (x, y, extras).
        normalizer: If given, fit this normalizer; otherwise create a new one.
        max_samples: If set, use at most this many samples to compute stats.
        seq_length_key: Key in extras for per-sample valid length (optional).

    Returns:
        Fitted TimeSeriesFeatureNormalizer.
    """
    # If a cached normalizer is available, load and return it immediately.
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.is_file():
            logger.debug("Found cached normalizer at '{}'; loading.", cache_path)
            return TimeSeriesFeatureNormalizer.load(cache_path)

    if normalizer is None:
        normalizer = TimeSeriesFeatureNormalizer()

    n = len(dataset)
    if max_samples is not None:
        n = min(n, max_samples)

    xs: List[Union[torch.Tensor, np.ndarray]] = []
    seq_lengths: Optional[List[int]] = []

    logger.debug("Fitting TimeSeriesFeatureNormalizer from dataset (n_samples={}).", n)
    for i in range(n):
        x, y, extras = dataset[i]
        if isinstance(x, torch.Tensor):
            x = x.numpy()
        x = np.asarray(x, dtype=np.float64)
        xs.append(x)
        if seq_length_key in extras:
            seq_lengths.append(int(extras[seq_length_key]))

    if len(seq_lengths) != len(xs):
        seq_lengths = None
    elif len(seq_lengths) == 0:
        seq_lengths = None

    if seq_lengths is not None:
        X = np.stack([x for x in xs], axis=0)  # (N, T, F)
        normalizer.fit(X, seq_lengths=seq_lengths)
    else:
        normalizer.fit(xs)

    # Optionally cache to disk for reuse.
    if cache_path is not None:
        normalizer.save(cache_path)

    return normalizer
