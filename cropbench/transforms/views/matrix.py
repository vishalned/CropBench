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

from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
from tqdm.auto import tqdm


def _tensor_to_numpy(x: Any) -> np.ndarray:
    """Convert a torch.Tensor or array-like to a numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _flatten_sample(x: Dict[str, Any]) -> np.ndarray:
    """
    Flatten a single sample x (dict of modalities) to a 1D feature vector.

    Assumes:
      - x is a dict[str, tensor/array]
      - each value can be flattened with .reshape(-1)
      - all samples for a given dataset produce the same total length D

    The values are concatenated in a deterministic (sorted-key) order.
    """
    parts: List[np.ndarray] = []
    for key in sorted(x.keys()):
        v = _tensor_to_numpy(x[key])
        parts.append(v.reshape(-1))
    return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float32)


def dataset_to_matrix(
    dataset: Any,
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Convert a dataset returning (x, y, extras) into matrix form for naive baselines.

    Args:
        dataset: any object with __len__ and __getitem__ that returns
                 (x, y, extras) where x is a dict of tensors/arrays;
                 y is scalar/1D; extras is a dict.
        max_samples: optional cap on the number of samples to use.
                     If None, use the full dataset.

    Returns:
        X: (N, D) numpy array of flattened features
        y: (N,)  numpy array of targets
        extras_list: list of extras dicts (length N), passed through unchanged
                     for downstream use (e.g. years, ids).
    """
    rows: List[np.ndarray] = []
    targets: List[float] = []
    extras_list: List[Dict[str, Any]] = []

    n_total = len(dataset)
    n = n_total if max_samples is None else min(n_total, max_samples)

    for i in tqdm(
        range(n),
        total=n,
        desc="Building matrix view",
        position=0,
        leave=True,
    ):
        x, y, extras = dataset[i]
        row = _flatten_sample(x)
        rows.append(row.astype(np.float32))

        targets.append(_tensor_to_numpy(y).reshape(-1)[0])
        extras_list.append(extras)

    return np.stack(rows, axis=0), np.asarray(targets), extras_list