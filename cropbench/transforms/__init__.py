"""
Transforms for CropBench datasets.

This package groups together:

- Normalization:
    - compute_dataset_stats(dataset, path, ...)
    - NormalizedDataset(dataset, stats_path)
- Aggregation:
    - TemporalAggregationDataset
    - SpatialFlatteningDataset
- Views:
    - dataset_to_matrix (for naive/tabular baselines)

All of these operate on datasets returning (x, y, extras).
"""

from .normalization import (
    DEFAULT_EPS,
    NormalizedDataset,
    compute_dataset_stats,
    load_dataset_stats,
)
from .aggregation import TemporalAggregationDataset, SpatialFlatteningDataset
from .views import dataset_to_matrix, dataset_to_matrix_dataloader
from .views import collect_sequences, collect_years_and_targets
from .selection import FeatureSelectionDataset

__all__ = [
    "DEFAULT_EPS",
    "NormalizedDataset",
    "compute_dataset_stats",
    "load_dataset_stats",
    "TemporalAggregationDataset",
    "SpatialFlatteningDataset",
    "FeatureSelectionDataset",
    "dataset_to_matrix",
    "dataset_to_matrix_dataloader",
    "collect_sequences",
    "collect_years_and_targets",
]
