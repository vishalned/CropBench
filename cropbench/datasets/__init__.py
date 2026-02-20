"""
Dataset modules for CropBench
"""

from .base import BaseCropDataset
from .breizhcrop import BreizhCropDataset
from .africa_crop_type_mapping import AfricaCropTypeMappingDataset, AfricaSpatialFlatteningDataset, AfricaTemporalAggregationDataset
from .cybench import CYBenchYieldDataset
from .phenology_timeseries import (
    PhenologyTimeSeriesConfig,
    PhenologyTimeSeriesDataset,
)
from .yieldmapping_switzerland import (
    YieldMappingConfig,
    YieldMappingDataset,
)
from .processing import SpatialFlatteningDataset, TemporalAggregationDataset

__all__ = [
    "BaseCropDataset",
    "BreizhCropDataset",
    "AfricaCropTypeMappingDataset",
    "CYBenchYieldDataset",
    "PhenologyTimeSeriesConfig",
    "PhenologyTimeSeriesDataset",
    "YieldMappingConfig",
    "YieldMappingDataset",
    "AfricaSpatialFlatteningDataset",
    "AfricaTemporalAggregationDataset",
    "SpatialFlatteningDataset",
    "TemporalAggregationDataset",
]

