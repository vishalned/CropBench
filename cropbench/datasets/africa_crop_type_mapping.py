"""
Africa Crop Type Mapping Dataset

Reimplementation of the crop type mapping dataset for Africa (Ghana and South Sudan).
This dataset contains satellite imagery from S1, S2, and Planet satellites with
crop type labels for semantic segmentation.
"""

import json
import os
from pathlib import Path
from typing import Tuple, Optional, Dict
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms

from .base import BaseCropDataset

# Band indices
BANDS = {
    's1': {'VV': 0, 'VH': 1, 'RATIO': 2},
    's2': {
        '10': {'BLUE': 0, 'GREEN': 1, 'RED': 2, 'RDED1': 3, 'RDED2': 4, 'RDED3': 5, 
               'NIR': 6, 'RDED4': 7, 'SWIR1': 8, 'SWIR2': 9},
        '4': {'BLUE': 0, 'GREEN': 1, 'RED': 2, 'NIR': 3}
    },
    'planet': {'4': {'BLUE': 0, 'GREEN': 1, 'RED': 2, 'NIR': 3}}
}

# Normalization statistics per country
MEANS = {
    's1': {
        'ghana': torch.Tensor([-10.50, -17.24, 1.17]),
        'southsudan': torch.Tensor([-9.02, -15.26, 1.15])
    },
    's2': {
        'ghana': torch.Tensor([2620.00, 2519.89, 2630.31, 2739.81, 3225.22, 3562.64, 
                                3356.57, 3788.05, 2915.40, 2102.65]),
        'southsudan': torch.Tensor([2119.15, 2061.95, 2127.71, 2277.60, 2784.21, 3088.40, 
                                     2939.33, 3308.03, 2597.14, 1834.81])
    },
    'planet': {
        'ghana': torch.Tensor([1264.81, 1255.25, 1271.10, 2033.22]),
        'southsudan': torch.Tensor([1091.30, 1092.23, 1029.28, 2137.77])
    },
    's2_cldfltr': {
        'ghana': torch.Tensor([1362.68, 1317.62, 1410.74, 1580.05, 2066.06, 2373.60, 
                                2254.70, 2629.11, 2597.50, 1818.43]),
        'southsudan': torch.Tensor([1137.58, 1127.62, 1173.28, 1341.70, 1877.70, 2180.27, 
                                     2072.11, 2427.68, 2308.98, 1544.26])
    }
}

STDS = {
    's1': {
        'ghana': torch.Tensor([3.57, 4.86, 5.60]),
        'southsudan': torch.Tensor([4.49, 6.68, 21.75])
    },
    's2': {
        'ghana': torch.Tensor([2171.62, 2085.69, 2174.37, 2084.56, 2058.97, 2117.31, 
                                1988.70, 2099.78, 1209.48, 918.19]),
        'southsudan': torch.Tensor([2113.41, 2026.64, 2126.10, 2093.35, 2066.81, 2114.85, 
                                     2049.70, 2111.51, 1320.97, 1029.58])
    },
    'planet': {
        'ghana': torch.Tensor([602.51, 598.66, 637.06, 966.27]),
        'southsudan': torch.Tensor([526.06, 517.05, 543.74, 1022.14])
    },
    's2_cldfltr': {
        'ghana': torch.Tensor([511.19, 495.87, 591.44, 590.27, 745.81, 882.05, 811.14, 
                                959.09, 964.64, 809.53]),
        'southsudan': torch.Tensor([548.64, 547.45, 660.28, 677.55, 896.28, 1066.91, 
                                     1006.01, 1173.19, 1167.74, 865.42])
    }
}

# Dataset constants
NUM_CLASSES = {'ghana': 4, 'southsudan': 4}
GRID_SIZE = {'ghana': 256, 'southsudan': 256}
IMG_DIM = 64
PLANET_DIM = 212

CROPS = {
    'ghana': ['groundnut', 'maize', 'rice', 'soya bean'],
    'southsudan': ['sorghum', 'maize', 'rice', 'groundnut']
}


class AfricaCropTypeMappingDataset(BaseCropDataset):
    """
    Africa Crop Type Mapping Dataset.
    
    This dataset contains satellite imagery from Sentinel-1, Sentinel-2, and Planet
    satellites with crop type labels for semantic segmentation in Africa.
    
    Returns:
        __getitem__ returns (x_dict, y_map, extras_dict) where:
        - x_dict: Dictionary with keys 's1', 's2', 'planet', each containing 
                 tensors of shape (C, H, W, T) where C=channels, H=W=64, T=time steps
        - y_map: Crop type label map as tensor of shape (H, W) with integer labels (0-3)
        - extras_dict: Dictionary with 'location_id' key
    
    Supported countries:
        - 'ghana' (or 'official')
        - 'southsudan'
    
    Args:
        root_dir: Root directory containing the dataset
        country: Country name ('ghana' or 'southsudan')
        split: Dataset split ('train', 'val', 'test')
        resize_planet: Whether to resize Planet imagery to 64x64 (default: False)
        calculate_bands: Whether to calculate NDVI and GCVI bands (default: True)
        normalize: Whether to normalize bands (default: True)
    """
    
    CLASS_NAMES = {
        'ghana': ['groundnut', 'maize', 'rice', 'soya bean'],
        'southsudan': ['sorghum', 'maize', 'rice', 'groundnut']
    }
    
    def __init__(
        self,
        root_dir: str = 'data',
        country: str = 'ghana',
        split: str = 'train',
        resize_planet: bool = False,
        calculate_bands: bool = True,
        normalize: bool = True
    ):
        self.root_dir = Path(root_dir)
        self._resize_planet = resize_planet
        self._calculate_bands = calculate_bands
        self._normalize = normalize
        
        # Handle country name
        if country in ['official', 'ghana']:
            self._country = 'ghana'
        elif country == 'southsudan':
            self._country = 'southsudan'
        else:
            raise ValueError(f"Country {country} not recognized. Must be 'ghana' or 'southsudan'")
        
        # Load split information
        split_file = self.root_dir / self._country / 'list_eval_partition.csv'
        if not split_file.exists():
            raise FileNotFoundError(
                f"Dataset not found at {split_file}. "
                "Please download the dataset first."
            )
        
        split_df = pd.read_csv(split_file)
        
        # Filter by split
        split_dict = {'train': 0, 'val': 1, 'test': 2}
        if split not in split_dict:
            raise ValueError(f"Split {split} not recognized. Must be 'train', 'val', or 'test'")
        
        split_mask = split_df['partition'] == split_dict[split]
        self._split_df = split_df[split_mask].reset_index(drop=True)
        self._y_array = torch.from_numpy(self._split_df['id'].values)
        
        # Cache properties
        self._num_classes = NUM_CLASSES[self._country]
        self._sequence_length = None
        self._num_features = None
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self._split_df)
    
    def __getitem__(self, idx: int):
        """
        Get a single sample from the dataset.
        
        Returns:
            Tuple of (x, y, extras) where:
            - x: Dictionary with keys 's1', 's2', 'planet', each containing 
                 tensors of shape (C, H, W, T)
            - y: Label tensor of shape (H, W) with crop type labels
            - extras: Dictionary with 'location_id' key
        """
        loc_id = f'{self._y_array[idx].item():06d}'
        location_id = self._y_array[idx].item()
        
        # Load input data
        x = self._get_input(loc_id)
        
        # Load label
        y = self._get_label(loc_id)
        
        # Return extras dict with location_id
        extras = {'location_id': location_id}
        return x, y, extras
    
    def _get_input(self, loc_id: str) -> Dict[str, torch.Tensor]:
        """Load and process input satellite imagery."""
        # Load NPZ file
        npy_file = self.root_dir / self._country / 'npy' / f'{self._country}_{loc_id}.npz'
        images = np.load(npy_file)
        
        s1 = torch.from_numpy(images['s1'])
        s2 = torch.from_numpy(images['s2'].astype(np.int32))
        planet = torch.from_numpy(images['planet'].astype(np.int32))
        
        # Resize Planet if requested
        if self._resize_planet:
            planet = planet.permute(3, 0, 1, 2)
            planet = transforms.Resize(IMG_DIM)(planet)
            planet = planet.permute(1, 2, 3, 0)
        else:
            planet = planet.permute(3, 0, 1, 2)
            planet = transforms.CenterCrop(PLANET_DIM)(planet)
            planet = planet.permute(1, 2, 3, 0)
        
        # Calculate additional bands (NDVI, GCVI)
        if self._calculate_bands:
            ndvi_s2 = (s2[BANDS['s2']['10']['NIR']] - s2[BANDS['s2']['10']['RED']]) / \
                      (s2[BANDS['s2']['10']['NIR']] + s2[BANDS['s2']['10']['RED']] + 1e-8)
            ndvi_planet = (planet[BANDS['planet']['4']['NIR']] - planet[BANDS['planet']['4']['RED']]) / \
                          (planet[BANDS['planet']['4']['NIR']] + planet[BANDS['planet']['4']['RED']] + 1e-8)
            
            gcvi_s2 = (s2[BANDS['s2']['10']['NIR']] / (s2[BANDS['s2']['10']['GREEN']] + 1e-8)) - 1
            gcvi_planet = (planet[BANDS['planet']['4']['NIR']] / (planet[BANDS['planet']['4']['GREEN']] + 1e-8)) - 1
        
        # Normalize
        if self._normalize:
            s1 = self._normalization(s1, 's1')
            s2 = self._normalization(s2, 's2')
            planet = self._normalization(planet, 'planet')
        
        # Concatenate calculated bands
        if self._calculate_bands:
            s2 = torch.cat((s2, torch.unsqueeze(ndvi_s2, 0), torch.unsqueeze(gcvi_s2, 0)), 0)
            planet = torch.cat((planet, torch.unsqueeze(ndvi_planet, 0), torch.unsqueeze(gcvi_planet, 0)), 0)
        
        return {'s1': s1, 's2': s2, 'planet': planet}
    
    def _get_label(self, loc_id: str) -> torch.Tensor:
        """Load label tensor."""
        label_file = self.root_dir / self._country / 'truth' / f'{self._country}_{loc_id}.npz'
        label = np.load(label_file)['truth']
        return torch.from_numpy(label)
    
    def _pad(self, tensor: torch.Tensor) -> torch.Tensor:
        """Right pad or crop tensor to GRID_SIZE."""
        pad_size = GRID_SIZE[self._country] - tensor.shape[-1]
        if pad_size > 0:
            tensor = torch.nn.functional.pad(input=tensor, pad=(0, pad_size), value=0)
        elif pad_size < 0:
            tensor = tensor[..., :GRID_SIZE[self._country]]
        return tensor
    
    def _normalization(self, grid: torch.Tensor, satellite: str) -> torch.Tensor:
        """Normalize grid based on country-specific statistics."""
        num_bands = grid.shape[0]
        means = MEANS[satellite][self._country]
        stds = STDS[satellite][self._country]
        
        grid = (grid - means[:num_bands].reshape(num_bands, 1, 1, 1)) / \
               (stds[:num_bands].reshape(num_bands, 1, 1, 1) + 1e-8)
        
        return grid
    
    def get_metadata(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get metadata (dates) for a given sample.
        
        Returns:
            Dictionary with keys 's1', 's2', 'planet', each containing
            date tensors (integers in format YYYYMMDD)
        """
        loc_id = f'{self._y_array[idx].item():06d}'
        
        def _load_dates(satellite: str) -> torch.Tensor:
            json_file = self.root_dir / self._country / satellite / f'{satellite}_{self._country}_{loc_id}.json'
            with open(json_file, 'r') as f:
                dates_json = json.load(f)
            dates = np.array(dates_json['dates'])
            dates = np.char.replace(dates, '-', '')
            dates = torch.from_numpy(dates.astype(np.int64))
            return dates
        
        return {
            's1': _load_dates('s1'),
            's2': _load_dates('s2'),
            'planet': _load_dates('planet')
        }
    
    @property
    def num_classes(self) -> int:
        """Return the number of classes in the dataset."""
        return self._num_classes
    
    @property
    def sequence_length(self) -> int:
        """Return a representative sequence length (time steps) from the raw data."""
        if self._sequence_length is None:
            # Get sequence length from first sample (S2 time dimension)
            loc_id = f'{self._y_array[0].item():06d}'
            npy_file = self.root_dir / self._country / 'npy' / f'{self._country}_{loc_id}.npz'
            images = np.load(npy_file)
            self._sequence_length = images['s2'].shape[-1]
        return self._sequence_length
    
    @property
    def num_features(self) -> int:
        """Return the number of features per time step."""
        if self._num_features is None:
            # S2 has 10 base bands + 2 calculated = 12
            # S1 has 3 bands
            # Planet has 4 base + 2 calculated = 6
            # Total: 12 + 3 + 6 = 21 features
            base_features = 12 + 3 + 6  # s2 + s1 + planet
            self._num_features = base_features
        return self._num_features
    
    @property
    def country(self) -> str:
        """Return the country name."""
        return self._country
    
    @property
    def resize_planet(self) -> bool:
        """Whether Planet imagery is resized."""
        return self._resize_planet
    
    @property
    def calculate_bands(self) -> bool:
        """Whether additional bands are calculated."""
        return self._calculate_bands
    
    @property
    def normalize(self) -> bool:
        """Whether bands are normalized."""
        return self._normalize


class AfricaSpatialFlatteningDataset(torch.utils.data.Dataset):
    """
    Wrapper over AfricaCropTypeMappingDataset that flattens the spatial dimensions.

    - Base dataset returns a spatial patch per index: (x_dict, y_map, extras)
      where x_dict[k] has shape (C, H, W, T) and y_map has shape (H, W).
    - This wrapper redefines the index space so that each __getitem__ returns
      a **single pixel** (one location in H×W), suitable for models that
      operate on per-pixel time series.

    The returned sample is:
        x_pixel_dict: dict[key -> Tensor of shape (C, T)]
        y_pixel:      scalar label for that pixel
        extras_pixel: extras dict augmented with:
                      - 'sample_index': index in the base dataset
                      - 'row', 'col':  pixel coordinates within the patch
    """

    def __init__(self, base_dataset: AfricaCropTypeMappingDataset):
        self.base_dataset = base_dataset

        # Inspect first sample to infer spatial dimensions
        x0, y0, _ = self.base_dataset[0]
        if not isinstance(x0, dict):
            raise TypeError(
                "AfricaSpatialFlatteningDataset expects base_dataset[idx] "
                "to return (x_dict, y, extras) with x_dict a dict."
            )

        first_tensor = next(iter(x0.values()))
        if first_tensor.ndim != 4:
            raise ValueError(
                "Expected tensors in x_dict to have shape (C, H, W, T). "
                f"Got tensor with shape {tuple(first_tensor.shape)}."
            )

        _, H, W, _ = first_tensor.shape
        self._height = int(H)
        self._width = int(W)
        self._pixels_per_sample = self._height * self._width

    def __len__(self) -> int:
        return len(self.base_dataset) * self._pixels_per_sample

    def _unravel_index(self, flat_idx: int) -> Tuple[int, int, int]:
        """
        Map a flattened pixel index to (sample_index, row, col).
        """
        sample_index = flat_idx // self._pixels_per_sample
        pixel_index = flat_idx % self._pixels_per_sample
        row = pixel_index // self._width
        col = pixel_index % self._width
        return int(sample_index), int(row), int(col)

    def __getitem__(self, idx: int):
        sample_index, row, col = self._unravel_index(idx)

        x_dict, y_map, extras = self.base_dataset[sample_index]

        # Extract per-pixel time series for each modality:
        # (C, H, W, T) -> (C, T) by selecting [ :, row, col, : ]
        x_pixel: Dict[str, torch.Tensor] = {}
        for key, tensor in x_dict.items():
            if tensor.ndim != 4:
                raise ValueError(
                    "AfricaSpatialFlatteningDataset expects tensors in x_dict "
                    f"to have shape (C, H, W, T). Got shape {tuple(tensor.shape)} for key '{key}'."
                )
            x_pixel[key] = tensor[:, row, col, :]

        y_pixel = y_map[row, col]

        extras_pixel = dict(extras)
        extras_pixel.update(
            {
                "sample_index": int(sample_index),
                "row": int(row),
                "col": int(col),
            }
        )

        return x_pixel, y_pixel, extras_pixel


class AfricaTemporalAggregationDataset(torch.utils.data.Dataset):
    """
    Wrapper over AfricaCropTypeMappingDataset that aggregates the temporal axis
    using date metadata.

    This wrapper **redefines the data content** while keeping the index space
    the same as the base dataset:

        base[idx] -> (x_dict, y_map, extras)
        aggregated[idx] -> (x_agg_dict, y_map, extras)

    Each tensor in x_dict with shape (C, H, W, T) is transformed to
    (C, H, W, B) where B is the number of time buckets determined by `freq`:

    - freq='weekly'   -> 52 buckets (approx. 1 per week)
    - freq='biweekly' -> 26 buckets (approx. 2 weeks per bucket)
    - freq='monthly'  -> 12 buckets (calendar months)
    - freq='dekad'    -> 36 buckets (10-day periods)
    """

    def __init__(
        self,
        base_dataset: AfricaCropTypeMappingDataset,
        freq: str = "weekly",
    ):
        if freq not in {"weekly", "biweekly", "monthly", "dekad"}:
            raise ValueError(
                f"freq must be one of 'weekly', 'biweekly', 'monthly', 'dekad', got {freq!r}"
            )
        self.base_dataset = base_dataset
        self.freq = freq

    def __len__(self) -> int:
        return len(self.base_dataset)

    # ------------------------------------------------------------------
    # Time bucketing helpers
    # ------------------------------------------------------------------
    def _compute_buckets(self, dates: torch.Tensor) -> Tuple[np.ndarray, int]:
        """
        Compute bucket indices and number of buckets for a 1D dates tensor.

        Dates are integers in YYYYMMDD format (e.g., 20200115).
        """
        dates_np = dates.cpu().numpy().astype(np.int64)
        years = dates_np // 10000
        months = (dates_np % 10000) // 100
        days = dates_np % 100

        if self.freq == "monthly":
            # Simple calendar-month bucketing: 0..11
            bucket_indices = (months - 1).astype(np.int64)
            num_buckets = 12
        else:
            # Convert to day-of-year (0..365) using numpy datetime
            date_strs = [
                f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
                for y, m, d in zip(years, months, days)
            ]
            dates_array = np.array(date_strs, dtype="datetime64[D]")
            # Use year of first date as reference
            year0 = int(str(dates_array[0])[:4])
            year_start = np.datetime64(f"{year0:04d}-01-01")
            day_of_year = (dates_array - year_start).astype("timedelta64[D]").astype(int)

            if self.freq == "weekly":
                width = 7
                num_buckets = 52
            elif self.freq == "biweekly":
                width = 14
                num_buckets = 26
            elif self.freq == "dekad":
                width = 10
                num_buckets = 36
            else:
                raise RuntimeError(f"Unsupported freq: {self.freq}")

            bucket_indices = (day_of_year // width).astype(np.int64)
            bucket_indices = np.clip(bucket_indices, 0, num_buckets - 1)

        return bucket_indices, num_buckets

    def _aggregate_grid(
        self,
        grid: torch.Tensor,
        dates: torch.Tensor,
    ) -> torch.Tensor:
        """
        Aggregate a grid over time using mean within each time bucket.

        Args:
            grid:  Tensor of shape (C, H, W, T)
            dates: Tensor of shape (T,) with YYYYMMDD integers

        Returns:
            Aggregated tensor of shape (C, H, W, B)
        """
        if grid.ndim != 4:
            raise ValueError(
                "AfricaTemporalAggregationDataset expects tensors with shape "
                f"(C, H, W, T). Got {tuple(grid.shape)}."
            )

        C, H, W, T = grid.shape
        if T == 0:
            raise ValueError("Temporal dimension T is zero; cannot aggregate.")

        bucket_indices, num_buckets = self._compute_buckets(dates)
        if bucket_indices.shape[0] != T:
            raise ValueError(
                f"Length of dates ({bucket_indices.shape[0]}) does not match "
                f"time dimension T ({T})."
            )

        # Flatten spatial dims for efficient accumulation: (C*H*W, T)
        grid_flat = grid.reshape(C * H * W, T)
        out_flat = torch.zeros(
            (C * H * W, num_buckets), dtype=grid.dtype, device=grid.device
        )
        counts_flat = torch.zeros(
            (C * H * W, num_buckets), dtype=torch.long, device=grid.device
        )

        # Accumulate per bucket
        for t in range(T):
            b = int(bucket_indices[t])
            out_flat[:, b] += grid_flat[:, t]
            counts_flat[:, b] += 1

        # Avoid division by zero
        counts_safe = counts_flat.clamp_min(1).to(grid.dtype)
        out_flat = out_flat / counts_safe

        # Where count was zero (no observations), set to zero
        mask_zero = counts_flat == 0
        if mask_zero.any():
            out_flat[mask_zero] = 0.0

        return out_flat.reshape(C, H, W, num_buckets)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def __getitem__(self, idx: int):
        x_dict, y_map, extras = self.base_dataset[idx]
        metadata = self.base_dataset.get_metadata(idx)

        x_agg: Dict[str, torch.Tensor] = {}
        for key, tensor in x_dict.items():
            dates = metadata.get(key)
            if dates is None:
                # If we don't have dates for this modality, pass through unchanged
                x_agg[key] = tensor
            else:
                x_agg[key] = self._aggregate_grid(tensor, dates)

        return x_agg, y_map, extras
