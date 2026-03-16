"""
Utilities to compute and load dataset normalization statistics.

- compute_dataset_stats(dataset, path, ...): iterate over a train dataset and
  compute per-feature mean/std (for single-tensor or dict-style x); save to JSON.
- load_dataset_stats(path): load the JSON back for use in NormalizedDataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

DEFAULT_EPS = 1e-8


def _to_numpy(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _running_update(
    count: float,
    mean: np.ndarray,
    M2: np.ndarray,
    chunk: np.ndarray,
    axis: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Welford online update for mean and M2 (sum of squared differences from current mean)."""
    n = chunk.shape[axis]
    chunk_mean = np.mean(chunk, axis=axis)
    chunk_M2 = np.sum((chunk - np.expand_dims(chunk_mean, axis=axis)) ** 2, axis=axis)
    if count == 0:
        return float(n), chunk_mean.copy(), chunk_M2.copy()
    total = count + n
    delta = chunk_mean - mean
    new_mean = mean + delta * (n / total)
    new_M2 = M2 + chunk_M2 + (delta**2) * count * n / total
    return total, new_mean, new_M2


def compute_dataset_stats(
    dataset: Dataset,
    path: Union[str, Path],
    *,
    max_samples: Optional[int] = None,
    eps: float = DEFAULT_EPS,
    feature_axis: int = 0,
    force_recompute: bool = False,
) -> Path:
    """
    Compute per-feature mean and std by iterating over the dataset, then save to a JSON file.

    The dataset must return (x, y, extras). x can be:
    - A tensor of shape (F, T) or (F,) — one set of stats (mean, std) of length F.
    - A dict of str -> tensor — one set of stats per key (for static + temporal, e.g. CYBench).

    Only the train split should be passed; stats are computed over all samples (and, for temporal,
    over all time steps). Uses a single pass; no DataLoader (avoids collate complexity).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and not force_recompute:
        logger.debug("Stats file already exists at '{}'; skipping recompute.", path)
        return path

    n = len(dataset)
    if max_samples is not None:
        n = min(n, max_samples)

    # Accumulate per-key (for dict) or single "__single__" (for tensor)
    # Each entry: {count, mean, M2} with 1D arrays of length F
    accum: Dict[str, Dict[str, Any]] = {}

    def ensure_key(key: str, F: int):
        if key not in accum:
            accum[key] = {
                "count": 0.0,
                "mean": np.zeros(F, dtype=np.float64),
                "M2": np.zeros(F, dtype=np.float64),
            }

    def update_key(key: str, arr: np.ndarray):
        if arr.ndim == 0:
            arr = np.atleast_1d(arr)
        if feature_axis != 0:
            arr = np.moveaxis(arr, feature_axis, 0)
        F = arr.shape[0]
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        # arr is (F, T) or (F, 1)
        ensure_key(key, F)
        c, m, m2 = accum[key]["count"], accum[key]["mean"], accum[key]["M2"]
        total, new_mean, new_M2 = _running_update(
            c, m, m2, arr.astype(np.float64), axis=1
        )
        accum[key]["count"] = total
        accum[key]["mean"] = new_mean
        accum[key]["M2"] = new_M2

    logger.debug("Computing normalization stats from dataset (n_samples={}).", n)
    for i in range(n):
        x, y, extras = dataset[i]
        if isinstance(x, dict):
            for k, v in x.items():
                v_np = _to_numpy(v)
                update_key(k, v_np)
        else:
            v_np = _to_numpy(x)
            update_key("__single__", v_np)

    # Log final counts to verify how many observations were accumulated per key
    logger.debug(
        "Normalization stats counts per key: {}",
        {k: float(v["count"]) for k, v in accum.items()},
    )

    # Convert to mean and std
    out: Dict[str, Any] = {"eps": eps, "feature_axis": feature_axis}
    if "__single__" in accum:
        c = accum["__single__"]["count"]
        mean = accum["__single__"]["mean"]
        std = np.sqrt(np.maximum(accum["__single__"]["M2"] / c, 0.0))
        std = np.where(std > 0, std, 1.0)
        out["mean"] = mean.tolist()
        out["std"] = std.tolist()
    else:
        out["keys"] = list(accum.keys())
        out["stats"] = {}
        for k in out["keys"]:
            c = accum[k]["count"]
            mean = accum[k]["mean"]
            std = np.sqrt(np.maximum(accum[k]["M2"] / c, 0.0))
            std = np.where(std > 0, std, 1.0)
            out["stats"][k] = {"mean": mean.tolist(), "std": std.tolist()}

    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    logger.debug("Saved normalization stats to '{}'.", path)
    return path


def load_dataset_stats(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a stats JSON produced by compute_dataset_stats."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Stats file not found: {path}")
    with open(path) as f:
        return json.load(f)
