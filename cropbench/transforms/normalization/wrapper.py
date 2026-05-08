"""
Dataset wrapper that applies normalization in __getitem__ using stats saved to JSON.

- NormalizedDataset(dataset, stats_path): wraps any dataset whose __getitem__ returns
  (x, y, extras) and applies per-feature normalization, using stats from
  compute_dataset_stats().
"""

from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from .stats import DEFAULT_EPS, load_dataset_stats


class NormalizedDataset(Dataset):
    """
    Wraps a dataset that returns (x, y, extras) and applies normalization in __getitem__
    using stats loaded from a JSON file (produced by compute_dataset_stats on the train set).

    Use after base dataset and optionally after spatial/temporal wrappers. Wrap train/val/test
    with the same stats path so normalization is consistent.

    Example:
        compute_dataset_stats(train_ds, "data/train_normalizer_stats.json")
        train_ds = NormalizedDataset(train_ds, "data/train_normalizer_stats.json")
        val_ds = NormalizedDataset(val_ds, "data/train_normalizer_stats.json")
    """

    def __init__(
        self,
        dataset: Dataset,
        stats_path: Union[str, str],
        scale_factor: Optional[float] = None,
    ):
        self._dataset = dataset
        self._stats = load_dataset_stats(stats_path)
        self._eps = float(self._stats.get("eps", DEFAULT_EPS))
        self._feature_axis = int(self._stats.get("feature_axis", 0))
        self._scale_factor = scale_factor

    def _scale(self, x: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        return x * self._scale_factor

    def _zscore(
        self, x: Union[torch.Tensor, np.ndarray], mean: List[float], std: List[float]
    ) -> torch.Tensor:
        mean_a = np.array(mean, dtype=np.float64)
        std_a = np.array(std, dtype=np.float64)
        is_torch = isinstance(x, torch.Tensor)
        if is_torch:
            device, dtype = x.device, x.dtype
            x_np = x.detach().cpu().numpy()
        else:
            x_np = np.asarray(x, dtype=np.float64)
        if x_np.ndim == 0:
            # Treat scalar as a single-feature vector so broadcasting works
            x_np = x_np.reshape(1)
        # Broadcast (F,) to the feature axis of x
        ax = (
            self._feature_axis
            if self._feature_axis >= 0
            else x_np.ndim + self._feature_axis
        )
        sh = [1] * x_np.ndim
        sh[ax] = mean_a.size
        mean_bc = mean_a.reshape(sh)
        std_bc = std_a.reshape(sh)
        out = (x_np - mean_bc) / (std_bc + self._eps)
        if is_torch:
            return torch.from_numpy(out.astype(np.float32)).to(
                device=device, dtype=dtype
            )
        return torch.from_numpy(out.astype(np.float32))

    def __len__(self) -> int:
        return len(self._dataset)

    def _apply(
        self,
        x: Union[torch.Tensor, np.ndarray],
        mean: List[float],
        std: List[float],
        scale_factor: Optional[float] = None,
    ) -> torch.Tensor:
        if scale_factor is not None:
            return self._scale(x)
        return self._zscore(x, mean, std)

    def __getitem__(self, idx: int):
        x, y, extras = self._dataset[idx]
        stats_per_key = self._stats["stats"]
        if isinstance(x, dict):
            x_norm = {}
            for k, v in x.items():
                if k in stats_per_key:
                    mean = stats_per_key[k]["mean"]
                    std = stats_per_key[k]["std"]
                    
                    # If we have subsetted the data and have kept_indices
                    kept = extras.get("_kept_indices", {}).get(k, "all")
                    if kept != "all":
                        # subset the mean and std if they haven't been recomputed
                        if len(mean) > len(kept):
                            mean = [mean[i] for i in kept]
                            std = [std[i] for i in kept]
                    
                    x_norm[k] = self._apply(
                        v,
                        mean,
                        std,
                        self._scale_factor,
                    )
                else:
                    x_norm[k] = v
            return x_norm, y, extras
        raise RuntimeError(
            "Stats format does not match x type (single tensor vs dict)."
        )

    @property
    def num_classes(self) -> int:
        return getattr(self._dataset, "num_classes", 1)

    @property
    def sequence_length(self) -> int:
        return getattr(self._dataset, "sequence_length", 0)

    @property
    def num_features(self) -> int:
        return getattr(self._dataset, "num_features", 0)
