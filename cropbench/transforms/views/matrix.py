"""
Utilities to convert CropBench datasets into matrix form for naive baselines.

The main entry point is `dataset_to_matrix`, which iterates over a dataset
returning (x, y, extras) and builds:

    X: (N, D) numpy array of flattened features
    y: (N,)  numpy array of targets

This is intended for tree/boosting/linear baselines (RF, XGBoost, etc.),
not for the deep LSTM/Transformer models.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch


def _tensor_to_numpy(x: Any) -> np.ndarray:
    """Convert a torch.Tensor or array-like to a numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _flatten_sample(x: Any) -> np.ndarray:
    """
    Flatten a single sample x to a 1D feature vector.

    - If x is a tensor/array: flatten all dimensions -> (D,).
    - If x is a dict of tensors/arrays: flatten each value and concatenate
      along the feature axis in a deterministic (sorted-key) order.
    """
    if isinstance(x, dict):
        parts: List[np.ndarray] = []
        for key in sorted(x.keys()):
            v = _tensor_to_numpy(x[key])
            parts.append(v.reshape(-1))
        return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float32)

    v = _tensor_to_numpy(x)
    return v.reshape(-1)


def dataset_to_matrix(
    dataset: Any,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Convert a dataset returning (x, y, extras) into matrix form for naive baselines.

    Args:
        dataset: any object with __len__ and __getitem__ that returns
                 (x, y, extras) where x can be a tensor, numpy array, or dict
                 of tensors/arrays; y is scalar/1D; extras is a dict.

    Returns:
        X: (N, D) numpy array of flattened features
        y: (N,)  numpy array of targets
        extras_list: list of extras dicts (length N), passed through unchanged
                     for downstream use (e.g. years for yield trend baselines).
    """
    rows: List[np.ndarray] = []
    targets: List[float] = []
    extras_list: List[Dict[str, Any]] = []

    n = len(dataset)
    for i in range(n):
        x, y, extras = dataset[i]
        row = _flatten_sample(x)
        rows.append(row.astype(np.float32))
        # y may be tensor or scalar; convert to float for regression or int for classification later
        if isinstance(y, torch.Tensor):
            y_val = y.detach().cpu().numpy().reshape(-1)[0]
        else:
            y_val = np.asarray(y).reshape(-1)[0]
        targets.append(y_val)
        extras_list.append(extras)

    if not rows:
        raise ValueError("dataset_to_matrix: dataset is empty.")

    # Ensure all rows have same length by padding/truncating if needed.
    # For now, we assume the dataset returns consistent shapes; raise if not.
    dims = {row.shape[0] for row in rows}
    if len(dims) != 1:
        raise ValueError(
            f"dataset_to_matrix: inconsistent flattened feature lengths {sorted(dims)}; "
            "ensure all samples produce the same feature dimensionality."
        )

    X = np.stack(rows, axis=0)  # (N, D)
    y_arr = np.asarray(targets)
    return X, y_arr, extras_list


__all__ = ["dataset_to_matrix"]

