from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import xarray as xr

# --- Band catalogue constants remain the same ---
S2_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B11", "B12", "B8A"]
WEATHER_BANDS = ["temp_mean", "temp_max", "temp_min", "total_prec"]
DEM_BANDS = ["aspect", "curvature", "dem", "slope", "twi"]
_SOIL_PROPS = ["cec", "cfvo", "clay", "nitrogen", "phh2o", "sand", "silt", "soc"]
_SOIL_DEPTHS = ["0-5", "5-15", "15-30", "30-60", "60-100", "100-200"]
SOIL_BANDS = [f"{prop}_{depth}" for prop in _SOIL_PROPS for depth in _SOIL_DEPTHS] + [
    f"{prop}_{depth}_uncertainty" for prop in _SOIL_PROPS for depth in _SOIL_DEPTHS
]
COORD_BANDS = ["coord_x", "coord_y", "coord_z"]

FEATURE_GROUPINGS: Dict[str, List[str]] = {
    "sentinel2": S2_BANDS,
    "weather":   WEATHER_BANDS,
    "dem":       DEM_BANDS,
    "soil":      SOIL_BANDS,
    "coords":    COORD_BANDS,
}
ALL_BANDS: List[str] = S2_BANDS + SOIL_BANDS + DEM_BANDS + WEATHER_BANDS + COORD_BANDS
NC_FILENAME = "merge_s2-soil-dem-weather-coords.nc"


class YieldSATDataset(Dataset):
    def __init__(
        self,
        root: Union[str, Path],
        country: str,
        split: Optional[str] = None,
        crop: Optional[str] = None,
        bands: Optional[List[str]] = None,
        feature_groupings: Optional[Dict[str, List[str]]] = None,
        split_strategy: str = "by_year",
        years_train: Optional[List[int]] = None,
        years_val: Optional[List[int]] = None,
        years_test: Optional[List[int]] = None,
        test_region: Optional[int] = None,
        val_fraction: float = 0.1,
        split_seed: int = 42,
        normalize: bool = True,
    ) -> None:
        super().__init__()

        self.root = Path(root)
        self.country = country
        self.split = split
        self.crop = crop
        self.split_strategy = split_strategy
        self.normalize = normalize
        
        # We will open this lazily in __getitem__ to prevent worker locking
        self.nc_path = self.root / country / "merged" / NC_FILENAME
        if not self.nc_path.exists():
            raise FileNotFoundError(f"NetCDF not found: {self.nc_path}")
            
        self._h5_file = None 

        self.bands = bands if bands is not None else list(ALL_BANDS)
        self.feature_groupings = (
            feature_groupings if feature_groupings is not None
            else {
                k: [b for b in v if b in self.bands]
                for k, v in FEATURE_GROUPINGS.items()
                if any(b in self.bands for b in v)
            }
        )

        # ------------------------------------------------------------------
        # STEP 1: Fast Metadata Extraction (Memory Safe)
        # ------------------------------------------------------------------
        # We use xarray ONLY once during setup to grab coordinates, masks, and stats.
        # This takes very little RAM.
        print("Extracting metadata and building index masks...")
        ds = xr.open_dataset(self.nc_path, engine="h5netcdf")

        raw_years = ds["year"].values.astype(int)
        if ds["year"].attrs:
            year_code_to_actual = {int(k): int(v) for k, v in ds["year"].attrs.items()}
            if year_code_to_actual and raw_years.max() <= max(year_code_to_actual.keys()):
                lookup = np.zeros(max(year_code_to_actual.keys()) + 1, dtype=int)
                for idx, yr in year_code_to_actual.items(): lookup[idx] = yr
                self._years = lookup[raw_years]
            else:
                self._years = raw_years
        else:
            self._years = raw_years

        self.crop_code_to_name = {int(k): str(v) for k, v in ds["crop"].attrs.items()}
        self.crop_name_to_code = {v.lower(): k for k, v in self.crop_code_to_name.items()}

        nc_bands = list(ds.coords["band"].values)
        self._band_pos = [nc_bands.index(b) for b in self.bands]

        band_to_local = {b: i for i, b in enumerate(self.bands)}
        self._group_indices = {
            grp: [band_to_local[b] for b in grp_bands if b in band_to_local]
            for grp, grp_bands in self.feature_groupings.items()
        }

        # Build mask
        n_total = len(ds.coords["index"])
        mask = np.ones(n_total, dtype=bool)

        if self.crop is not None:
            crop_lower = self.crop.lower()
            if crop_lower in self.crop_name_to_code:
                mask &= ds["crop"].values == self.crop_name_to_code[crop_lower]

        if split is not None:
            split_lower = split.lower()
            if split_strategy == "by_year":
                mask = self._apply_year_split(mask, split_lower, years_train, years_val, years_test)
            elif split_strategy == "leave_one_region_out":
                mask = self._apply_region_split(mask, ds["farm_identifier"].values, split_lower, test_region, val_fraction, split_seed)

        # Store ONLY the valid indices in RAM
        self._indices = np.where(mask)[0]

        if self.normalize:
            all_mean = ds["stats-mean"].values
            all_std = ds["stats-std"].values
            self._norm_mean = all_mean[self._band_pos].astype(np.float32)
            self._norm_std = np.where(all_std[self._band_pos] == 0, 1.0, all_std[self._band_pos]).astype(np.float32)

        # ------------------------------------------------------------------
        # STEP 2: Pre-compute dates
        # ------------------------------------------------------------------
        # The times array is very small (1M * 24 = ~192MB). 
        # Caching this prevents millions of Pandas interpolations during training.
        print("Pre-computing timeline arrays...")
        raw_times = ds["times"].values[self._indices] # Only extract valid split times
        
        n_samples = len(self._indices)
        times_ns = pd.to_datetime(raw_times.ravel()).astype("int64").astype("float64").values.copy()
        times_ns[times_ns == float(np.iinfo(np.int64).min)] = np.nan
        times_ns = times_ns.reshape(n_samples, 24)
        
        df_times = pd.DataFrame(times_ns.T).interpolate(method="linear", axis=0).bfill(axis=0).ffill(axis=0).fillna(0)
        dt_final = pd.to_datetime(df_times.values.ravel().astype("int64"), unit='ns')
        dates_encoded_1d = (dt_final.year * 10_000 + dt_final.month * 100 + dt_final.day)
        dates_encoded_2d = np.asarray(dates_encoded_1d).reshape(24, n_samples)
        
        self._cached_dates = dates_encoded_2d.T.astype(np.int64)
        self._cached_years = self._years[self._indices].astype(np.int32)

        # VERY IMPORTANT: Close xarray so it releases all file descriptors before workers spawn.
        ds.close()
        print(f"Setup complete. Streaming {len(self._indices)} samples from disk.")

    # --- Split helpers ---
    def _apply_year_split(self, mask, split, years_train, years_val, years_test):
        years_val = years_val if years_val is not None else [int(self._years.max() - 1)]
        years_test = years_test if years_test is not None else [int(self._years.max())]
        if split == "test": mask &= np.isin(self._years, years_test)
        elif split == "val": mask &= np.isin(self._years, years_val)
        elif split == "train":
            held_out = years_test + years_val
            mask &= ~np.isin(self._years, held_out) if years_train is None else np.isin(self._years, years_train)
        return mask

    def _apply_region_split(self, mask, farm_arr, split, test_region, val_fraction, seed):
        farm_arr = farm_arr.astype(int)
        all_farms = np.unique(farm_arr[mask])
        if test_region is None or test_region not in all_farms:
            raise ValueError(f"Invalid test_region: {test_region}")
        remaining_farms = all_farms[all_farms != test_region]
        rng = np.random.default_rng(seed)
        rng.shuffle(remaining_farms)
        n_val = max(1, int(len(remaining_farms) * val_fraction))
        
        if split == "test": mask &= farm_arr == test_region
        elif split == "val": mask &= np.isin(farm_arr, remaining_farms[:n_val])
        elif split == "train": mask &= np.isin(farm_arr, remaining_farms[n_val:])
        return mask

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, Dict[str, Any]]:
        
        # ------------------------------------------------------------------
        # LAZY INITIALIZATION: Open h5py file ONLY inside the worker process
        # ------------------------------------------------------------------
        if self._h5_file is None:
            # swmr=True enables Single-Writer/Multiple-Reader, critical for parallel dataloading
            self._h5_file = h5py.File(self.nc_path, 'r', swmr=True)
            self._h5_sample = self._h5_file['sample']
            self._h5_target = self._h5_file['target']
            self._h5_crop = self._h5_file['crop']
            self._h5_farm = self._h5_file['farm_identifier']
            self._h5_seed = self._h5_file['seeding_date']
            self._h5_harv = self._h5_file['harvesting_date']
            self._h5_index = self._h5_file['index']

        global_idx = int(self._indices[idx])

        # 1. Read directly from the disk chunks via h5py. 
        # We read all bands for this pixel first, then slice, which is usually faster for contiguous HDF5 blocks.
        sample_raw = self._h5_sample[global_idx, :, :] 
        x_flat = sample_raw[:, self._band_pos].astype(np.float32)

        if self.normalize:
            x_flat = (x_flat - self._norm_mean[None, :]) / self._norm_std[None, :]

        x_flat = np.nan_to_num(x_flat, nan=0.0)
        x_CT = x_flat.T  # (C, T)
        
        x: Dict[str, torch.Tensor] = {
            grp: torch.from_numpy(x_CT[local_idx, :])
            for grp, local_idx in self._group_indices.items()
        }

        # 2. Extract targets and scalar metadata from disk
        y = torch.tensor([float(self._h5_target[global_idx])], dtype=torch.float32)
        dates = torch.from_numpy(self._cached_dates[idx])

        crop_code = int(self._h5_crop[global_idx])
        crop_name = self.crop_code_to_name.get(crop_code, str(crop_code))
        
        # Decode the string index safely from HDF5 bytes
        uuid_bytes = self._h5_index[global_idx]
        uuid_str = uuid_bytes.decode('utf-8') if isinstance(uuid_bytes, bytes) else str(uuid_bytes)

        extras: Dict[str, Any] = {
            "date":              dates,
            "dates":             dates,
            "feature_names":     list(x.keys()),
            "feature_groupings": self.feature_groupings,
            "index":             uuid_str,
            "crop":              crop_name,
            "year":              int(self._cached_years[idx]),
            "farm_identifier":   int(self._h5_farm[global_idx]),
            "country":           self.country,
            "seeding_date":      int(self._h5_seed[global_idx]),
            "harvesting_date":   int(self._h5_harv[global_idx]),
        }

        return x, y, extras

    @property
    def num_classes(self) -> int: return 1
    @property
    def n_time_steps(self) -> int: return 24
    @property
    def n_bands(self) -> int: return len(self.bands)