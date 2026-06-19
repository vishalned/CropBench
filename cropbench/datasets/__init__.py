"""
Dataset modules for CropBench
"""

from .base import BaseCropDataset
from .breizhcrop import BreizhCropDataset
from .africa_crop_type_mapping import AfricaCropTypeMappingDataset
from .cybench import CYBenchYieldDataset
from .phenology_timeseries import PhenologyTimeSeriesDataset
from .yieldmapping_switzerland import YieldMappingSwitzerlandDataset
from .cropharvest import CropHarvestDataset
from .yieldsat import YieldSATDataset

__all__ = [
    "BaseCropDataset",
    "BreizhCropDataset",
    "AfricaCropTypeMappingDataset",
    "CYBenchYieldDataset",
    "PhenologyTimeSeriesDataset",
    "YieldMappingSwitzerlandDataset",
    "CropHarvestDataset",
    "YieldSATDataset",
]
