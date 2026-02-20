"""
Generic dataset processing wrappers for CropBench.

Currently provides:
    - SpatialFlatteningDataset: converts patch-based spatial data to per-pixel samples.
    - TemporalAggregationDataset: aggregates temporal sequences into calendar-aligned buckets.
"""

from .spatial import SpatialFlatteningDataset
from .temporal import TemporalAggregationDataset

__all__ = [
    "SpatialFlatteningDataset",
    "TemporalAggregationDataset",
]

