"""
Transforms and normalization for CropBench datasets.

- compute_dataset_stats(dataset, path, ...): compute mean/std from a train dataset, save to JSON.
- NormalizedDataset(dataset, stats_path): wrap a dataset and normalize in __getitem__ using that file.

Supports single-tensor x (F, T) or (F,) and dict x (e.g. static + temporal keys).
"""

from .normalization import NormalizedDataset
from .stats import compute_dataset_stats, load_dataset_stats

__all__ = [
    "NormalizedDataset",
    "compute_dataset_stats",
    "load_dataset_stats",
]
