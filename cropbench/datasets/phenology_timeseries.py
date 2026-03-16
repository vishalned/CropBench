"""
Generic phenology time-series dataset for CropBench.

This implements a minimal, self-contained dataset that is suitable for
time-to-event phenology prediction (e.g. maize BBCH_51, other crops,
other regions) without depending on the PhenologyProject package.

It assumes you have already preprocessed your data into:

1) A NumPy ``.npz`` file with meteorological (or other) time-series features:
   - key ``"X"``: object array of length N, where each element is a float32 array
     of shape ``(T, F)`` (all sequences truncated to common length T = min(lengths))
   - key ``"dates"``: object array of length N, where each element is an int64 array
     of shape ``(T,)`` with dates in YYYYMMDD format (truncated to match T)
   - optional extra 1D arrays of length ``N`` (e.g. ``field_id``, ``year``)

2) A CSV file with phenology targets for the same ``N`` samples, aligned
   row-wise with ``X``:
   - required: one column with the target value (e.g. day-of-year of a stage)
   - optional: any other metadata columns (crop name, region, station id, etc.)

The dataset returns:
    x:  torch.FloatTensor of shape (F, T) - fixed-length time series
        (time is the last axis, following CropBench convention)
    y:  torch.FloatTensor scalar (regression target)
    extras: dict of metadata for that sample, including:
        - ``dates``: torch.LongTensor of shape (T,) with dates in YYYYMMDD format
        - other metadata from CSV and NPZ
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import torch

from .base import BaseCropDataset

from loguru import logger

FEATURE_GROUPINGS = {
    "meteo": ["temperature_2m", "daylight_duration"],
}


class PhenologyTimeSeriesDataset(BaseCropDataset):
    """
    Generic phenology time-series dataset for CropBench.

    - Works for maize or any other crop / region as long as you provide
      appropriately preprocessed ``X`` and phenology targets.
    - Treats the problem as regression (e.g. predict DOY or index of a stage).

    Parameters
    ----------
    meteo_npz_path
        Path to a ``.npz`` file with ``X`` (object array of (T,F) arrays),
        ``dates``, and optional 1D metadata arrays (e.g. field_id, year).
    phenology_csv_path
        Path to CSV with N rows aligned to the npz; must contain target_column.
    target_column
        Name of the CSV column for the target value (e.g. DOY).
    split
        ``"train"``, ``"val"``, or ``"test"``. Years are sorted chronologically
        and assigned to train (~70%), val (~15%), test (~15%).
    aggregate
        Optional; reserved for future use (e.g. weekly aggregation). Ignored if set.
    """

    def __init__(
        self,
        root_dir: str,
        crop_name: str,
        country: str,
        target_column: str = "target_doy",
        split: str = "train",
    ) -> None:
        self._target_column = target_column
        self.root_dir = root_dir
        self.crop_name = crop_name
        self.country = country
        # ------------------------------------------------------------------
        # Load time-series features from .npz
        # ------------------------------------------------------------------
        meteo_npz_path = Path(root_dir) / f"{crop_name}_{country}_meteo.npz"
        phenology_csv_path = Path(root_dir) / f"{crop_name}_{country}_phenology.csv"
        if not meteo_npz_path.is_file():
            raise FileNotFoundError(f"Meteo npz file not found: {meteo_npz_path}")
        if not phenology_csv_path.is_file():
            raise FileNotFoundError(
                f"Phenology csv file not found: {phenology_csv_path}"
            )

        # allow_pickle=True is needed because metadata arrays (e.g. crop_name)
        # may be stored as object/string arrays in the .npz file.
        npz = np.load(meteo_npz_path, allow_pickle=True)

        X_raw = npz["X"]
        df_raw = pd.read_csv(phenology_csv_path)
        # We calculate NaNs across the entire sequence for each sample
        nans_per_sample = np.array([np.isnan(s).sum() for s in X_raw])
        valid_mask = nans_per_sample < 1

        # Log the filtering results
        n_dropped = len(X_raw) - valid_mask.sum()
        logger.debug(f"Dropped {n_dropped} samples with > {1} NaNs.")

        # Filter all inputs simultaneously to keep them aligned
        self._X = X_raw[valid_mask]
        self._dates = npz["dates"][valid_mask]
        self._df = df_raw.iloc[np.where(valid_mask)[0]].reset_index(drop=True)

        # Filter metadata arrays in the npz
        self._npz_metadata = {
            k: (
                v[valid_mask]
                if (isinstance(v, np.ndarray) and len(v) == len(X_raw))
                else v
            )
            for k, v in npz.items()
            if k not in ["X", "dates"]
        }

        self._N = len(self._X)  # number of samples
        self._F = self._X[0].shape[1]  # number of features
        self._y = torch.as_tensor(
            self._df[self._target_column].to_numpy(), dtype=torch.float32
        )

        # Yearly split: first years = train, then val, then test (chronological)
        if "year" not in self._df.columns:
            raise ValueError(
                "Phenology CSV must contain a 'year' column for train/val/test split."
            )
        years = self._df["year"].to_numpy()
        unique_years = np.unique(years)
        unique_years.sort()

        n_years = len(unique_years)
        n_train = max(1, int(0.7 * n_years))
        n_val = max(0, int(0.15 * n_years))
        n_test = n_years - n_train - n_val
        if n_test < 0:
            n_test = 0
            n_val = n_years - n_train
        train_years = set(unique_years[:n_train])
        val_years = set(unique_years[n_train : n_train + n_val])
        test_years = set(unique_years[n_train + n_val :])
        split_lower = split.lower()
        if split_lower == "train":
            year_set = train_years
        elif split_lower == "val":
            year_set = val_years
        elif split_lower == "test":
            year_set = test_years
        else:
            raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")
        self._indices = np.nonzero(np.isin(years, list(year_set)))[0]
        self._N_split = len(self._indices)

        # For regression we conventionally say "1 class" so generic code works
        self._num_classes: Optional[int] = 1

    # ------------------------------------------------------------------
    # BaseCropDataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._N_split

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Returns:
            Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]
            - x: Dictionary with feature tensors:
                * meteo: torch.Tensor of shape (F, T) - fixed-length time series (temperature_2m, daylight_duration)
            - y: torch.Tensor scalar (regression target)
            - extras: dict of metadata for that sample
                - field_id
                - year
                - lat
                - lon
                - crop_name
                - bbch_code
                - dates
        """
        if idx < 0 or idx >= self._N_split:
            raise IndexError(
                f"Index {idx} out of range for dataset of size {self._N_split}"
            )
        real_idx = int(self._indices[idx])

        # Get sequence: (T, F) - all sequences are truncated to common length T
        x_np = self._X[real_idx]
        T = x_np.shape[0]

        # Transpose to (F, T) to match time-last convention
        x = torch.from_numpy(x_np.T).float()  # (F, T)

        y = self._y[real_idx]  # scalar

        # Build extras from phenology CSV (all columns except the target)
        row = self._df.iloc[real_idx]
        extras: Dict[str, Any] = {}
        for col in self._df.columns:
            if col == self._target_column:
                continue
            extras[col] = row[col]

        # Add dates
        dates_np = self._dates[real_idx]
        if len(dates_np) != T:
            raise ValueError(
                f"Mismatch: sample {idx} has {T} timesteps but {len(dates_np)} dates"
            )
        extras["dates"] = torch.from_numpy(dates_np).long()  # (T,)

        # Add any npz 1D metadata arrays (e.g. field_id, year, crop_name) if present
        for key, arr in self._npz_metadata.items():
            if arr.ndim == 1 and len(arr) == self._N:
                value = arr[real_idx]
                # Safely convert NumPy scalar types to Python scalars, but leave
                # plain Python strings / objects as-is.
                if isinstance(value, np.generic):
                    value = value.item()
                extras[key] = value

        x_grouped = {
            key: torch.stack(
                [x[features.index(feature_name)] for feature_name in features]
            )
            for key, features in FEATURE_GROUPINGS.items()
        }

        extras["feature_names"] = list(x_grouped.keys())
        extras["feature_groupings"] = FEATURE_GROUPINGS

        # Rename coordinate keys for nicer downstream usage
        extras["latitude"] = extras.pop("lat")
        extras["longitude"] = extras.pop("lon")

        return x_grouped, y, extras

    # ------------------------------------------------------------------
    # Shape / meta-information properties
    # ------------------------------------------------------------------

    @property
    def num_classes(self) -> int:
        # For regression there is not a true "num_classes"; return 1 by convention.
        return self._num_classes or 1

    @property
    def sequence_length(self) -> int:
        """
        Returns the fixed sequence length T (all sequences are truncated to this length).
        """
        if not hasattr(self, "_seq_length"):
            # All sequences have the same length after truncation
            if self._N_split > 0:
                self._seq_length = self._X[int(self._indices[0])].shape[0]
            else:
                self._seq_length = 0
        return self._seq_length

    @property
    def num_features(self) -> int:
        return self._F
