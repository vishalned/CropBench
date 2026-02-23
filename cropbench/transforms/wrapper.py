"""
Dataset wrappers that apply transforms (e.g. normalization) in __getitem__.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .normalization import TimeSeriesFeatureNormalizer


class NormalizedDataset:
    """
    Wraps a dataset that returns (x, y, extras) and applies a
    TimeSeriesFeatureNormalizer to x in __getitem__.

    Use for BreizhCrop, PhenologyTimeSeries, YieldMapping (and any dataset
    whose x is a tensor of shape (T, F)). Fit the normalizer on the train
    split only, then wrap train/val/test with the same normalizer for
    consistent normalization.

    Example:
        train_ds = PhenologyTimeSeriesDataset(meteo_npz_path="...", phenology_csv_path="...")
        normalizer = fit_normalizer_from_dataset(train_ds)
        train_ds = NormalizedDataset(train_ds, normalizer)
        val_ds = NormalizedDataset(val_ds, normalizer)
    """

    def __init__(
        self,
        dataset: Any,
        normalizer: TimeSeriesFeatureNormalizer,
    ):
        self._dataset = dataset
        self._normalizer = normalizer

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int) -> Tuple[Any, Any, Dict[str, Any]]:
        x, y, extras = self._dataset[idx]
        if isinstance(x, torch.Tensor):
            x_norm = self._normalizer.transform(x.numpy())
            x_norm = torch.from_numpy(x_norm).to(dtype=x.dtype)
        else:
            x_norm = self._normalizer.transform(x)
        return x_norm, y, extras

    @property
    def num_classes(self) -> int:
        return getattr(self._dataset, "num_classes", 1)

    @property
    def sequence_length(self) -> int:
        return getattr(self._dataset, "sequence_length", 0)

    @property
    def num_features(self) -> int:
        return getattr(self._dataset, "num_features", 0)
