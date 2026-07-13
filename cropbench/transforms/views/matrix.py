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
from torch.utils.data import DataLoader, Subset
from torch.utils.data._utils.collate import default_collate

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None


def _tensor_to_numpy(x: Any) -> np.ndarray:
    """Convert a torch.Tensor or array-like to a numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _flatten_sample(x: Dict[str, Any], static_modalities: Optional[List[str]] = None) -> np.ndarray:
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
        
        # Check if modality is static
        is_static = False
        if static_modalities is not None:
            is_static = key in static_modalities
        else:
            # Fallback temporal modalities list
            temporal_keys = {"sentinel2", "sentinel1", "agera5", "fapar", "meteo", "ndvi", "soil_moisture", "dynamic_features", "weather"}
            is_static = key not in temporal_keys
            
        if is_static:
            # If 2D (C, T) and T > 1, slice to keep only the first time step [:, 0:1]
            if v.ndim == 2 and v.shape[1] > 1:
                v = v[:, 0:1]
                
        parts.append(v.reshape(-1))
    return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float32)


def dataset_to_matrix(
    dataset: Any,
    max_samples: Optional[int] = None,
    static_modalities: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Convert a dataset returning (x, y, extras) into matrix form for naive baselines.

    Args:
        dataset: any object with __len__ and __getitem__ that returns
                 (x, y, extras) where x is a dict of tensors/arrays;
                 y is scalar/1D; extras is a dict.
        max_samples: optional cap on the number of samples to use.
                     If None, use the full dataset.
        static_modalities: optional list of static modality keys.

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

    for i in tqdm(range(n), desc="dataset_to_matrix"):
        x, y, extras = dataset[i]
        row = _flatten_sample(x, static_modalities)
        rows.append(row.astype(np.float32))

        targets.append(_tensor_to_numpy(y).reshape(-1)[0])
        extras_list.append(extras)

    return np.stack(rows, axis=0), np.asarray(targets), extras_list


def _matrix_collate_fn(
    batch: List[Tuple[Dict[str, Any], Any, Dict[str, Any]]],
) -> Tuple[Dict[str, Any], Any, List[Dict[str, Any]]]:
    """
    Collate (x, y, extras) batches while keeping extras as list[dict].

    We use torch's default_collate for x and y so modality tensors are batched
    exactly like in the training code paths.
    """
    xs = [item[0] for item in batch]
    ys = [item[1] for item in batch]
    extras_list = [item[2] for item in batch]
    return default_collate(xs), default_collate(ys), extras_list


def dataset_to_matrix_dataloader(
    dataset: Any,
    max_samples: Optional[int] = None,
    batch_size: int = 8,
    num_workers: int = 4,
    pin_memory: bool = False,
    static_modalities: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Convert dataset to matrix form using a DataLoader for higher throughput.

    This function is intended for larger datasets where DataLoader batching and
    workers can reduce Python overhead versus pure per-sample loops.
    """
    n_total = len(dataset)
    n = n_total if max_samples is None else min(n_total, max_samples)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32), []

    ds = dataset if n == n_total else Subset(dataset, range(n))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_matrix_collate_fn,
    )

    rows_chunks: List[np.ndarray] = []
    targets_chunks: List[np.ndarray] = []
    extras_all: List[Dict[str, Any]] = []
    sorted_keys: Optional[List[str]] = None

    loader_iter = (
        tqdm(loader, total=len(loader), desc="dataset_to_matrix_dataloader")
        if tqdm is not None
        else loader
    )

    for x_batch, y_batch, extras_batch in loader_iter:
        if sorted_keys is None:
            sorted_keys = sorted(x_batch.keys())

        parts: List[np.ndarray] = []
        for key in sorted_keys:
            v_np = _tensor_to_numpy(x_batch[key])
            
            is_static = False
            if static_modalities is not None:
                is_static = key in static_modalities
            else:
                temporal_keys = {"sentinel2", "sentinel1", "agera5", "fapar", "meteo", "ndvi", "soil_moisture", "dynamic_features", "weather"}
                is_static = key not in temporal_keys
                
            if is_static:
                # If 3D (B, C, T) and T > 1, slice to keep only the first time step [:, :, 0:1]
                if v_np.ndim == 3 and v_np.shape[2] > 1:
                    v_np = v_np[:, :, 0:1]
                    
            parts.append(v_np.reshape(v_np.shape[0], -1))

        X_batch = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
        y_np = _tensor_to_numpy(y_batch).reshape(-1)

        rows_chunks.append(X_batch)
        targets_chunks.append(y_np)
        extras_all.extend(extras_batch)

    X = np.concatenate(rows_chunks, axis=0) if rows_chunks else np.zeros((0, 0), dtype=np.float32)
    y = np.concatenate(targets_chunks, axis=0) if targets_chunks else np.zeros((0,), dtype=np.float32)
    return X, y, extras_all
