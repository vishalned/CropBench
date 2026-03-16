"""
Yield mapping time-series dataset for Switzerland (cereals and winter wheat). 2017-2021 (both included).

This is a light-weight wrapper around the external dataset from:

    Perich et al. (2022), "Pixel-based yield mapping and prediction from
    Sentinel-2 using spectral indices and neural networks".

Sample definition
-----------------

- One sample corresponds to **one pixel (`coord_id`) in one harvest year**.
- The target is the **end-of-season yield** for that pixel (e.g. `dry_yield`),
  treated as a regression target.
- Pixels are grouped into fields (`FID`), but the model operates at **pixel level**.

Input format (after preprocessing)
----------------------------------

Usage expects that you have first run the accompanying preprocessing script
(`preprocess_yieldmapping_switzerland.py`) to convert the original CSV files
from the external repo into:

1) A NumPy ``.npz`` file with:

   - ``X``: object array of length ``N``, where each element is a float32 array
     of shape **(T_i, F)** (variable-length sequences, no padding):
     - ``N``: number of pixel-year samples
     - ``T_i``: variable sequence length per sample (actual number of S2 scenes)
     - ``F``: number of features per time step (e.g. 10 S2 bands, optionally
       including weather channels if chosen in preprocessing)
   - ``dates``: object array of length ``N``, where each element is an int64 array
     of shape **(T_i,)** with dates in YYYYMMDD format
   - Optional extra 1D arrays of length ``N`` such as:
     - ``coord_id`` (str)
     - ``FID`` (field id, e.g. ``2019_P24``)
     - ``harvest_year`` (int)
     - ``crop`` (e.g. ``"ww"`` or ``"cereals"``)

2) A CSV file with ``N`` rows containing yield targets and metadata:

   - required: one column with the target yield value (default name: ``yield``)
   - optional: any extra metadata columns (e.g. ``coord_id``, ``FID``,
     ``harvest_year``, ``crop``).

What the dataset returns
------------------------

Each ``__getitem__`` call returns:

- ``x``: ``torch.FloatTensor`` of shape **(F, T_i)** – variable-length time series
  for that pixel-year (time is the last axis, following CropBench convention).
  Note that **T_i varies per sample** (no padding).
- ``y``: scalar ``torch.FloatTensor`` – yield (regression target).
- ``extras``: ``dict`` with metadata for that sample, including:
  - all non-target columns from the CSV (e.g. ``coord_id``, ``FID``,
    ``harvest_year``, ``crop``),
  - ``dates``: ``torch.LongTensor`` of shape **(T_i,)** with dates in YYYYMMDD format
  - plus any other 1D arrays in the NPZ
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from .base import BaseCropDataset

FEATURE_GROUPINGS = {
    "sentinel2": ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"],
    # 'meteo': ['avg_temp', 'day_rain', 'min_temp', 'max_temp'],
    "meteo": ["cum_rain", "avg_temp"],
}


class YieldMappingSwitzerlandDataset(BaseCropDataset):
    """
    Pixel-level yield mapping dataset for cereals / winter wheat in Switzerland.

    This is a regression dataset: predict pixel-level yield from S2-based
    time-series features (optionally including weather covariates, depending
    on how the preprocessing was done).

    Parameters
    ----------
    npz_path
        Path to ``.npz`` with ``X`` (object array of (T_i,F) arrays), ``dates``,
        and optional 1D metadata (e.g. coord_id, FID, harvest_year).
    targets_csv_path
        Path to CSV with N rows; must contain target_column and optionally harvest_year.
    target_column
        Name of the CSV column for the yield value.
    split
        ``"train"`` (2017–2019), ``"val"`` (2020), or ``"test"`` (2021).
    """

    # Yearly split: train = 2017, 2018, 2019; val = 2020; test = 2021
    TRAIN_YEARS = (2017, 2018, 2019)
    VAL_YEARS = (2020,)
    TEST_YEARS = (2021,)

    SPLIT_STRATEGY = "within_year"  # or "by_year"
    # config for within_year split
    SPLIT_YEAR = 2019
    SPLIT_SEED = 42
    TRAIN_FRACTION = 0.8
    VAL_FRACTION = 0.1

    def __init__(
        self,
        root_dir: str,
        crop_name: str,
        target_column: str = "yield",
        split: str = "train",
    ) -> None:
        self._target_column = target_column

        # ------------------------------------------------------------------
        # Load time-series features from .npz
        # ------------------------------------------------------------------
        self.root_dir = root_dir
        self.crop_name = crop_name

        npz_path = Path(root_dir) / f"yieldmapping_{crop_name}_timeseries.npz"
        targets_csv_path = Path(root_dir) / f"yieldmapping_{crop_name}_targets.csv"
        if not npz_path.is_file():
            raise FileNotFoundError(
                f"Yieldmapping timeseries npz file not found: {npz_path}"
            )

        # allow_pickle=True because some metadata arrays may be object/string
        npz = np.load(npz_path, allow_pickle=True)

        X = npz["X"]
        self._N = len(X)
        self._F = X[0].shape[1]
        self._X = X
        self._dates = npz["dates"]
        self._npz_metadata = {k: v for k, v in npz.items() if k not in ["X", "dates"]}

        # ------------------------------------------------------------------
        # Load yield targets from CSV
        # ------------------------------------------------------------------
        if not targets_csv_path.is_file():
            raise FileNotFoundError(
                f"Yieldmapping targets CSV not found: {targets_csv_path}"
            )

        df = pd.read_csv(targets_csv_path)
        if target_column not in df.columns:
            raise KeyError(
                f"Targets CSV '{targets_csv_path}' must contain column "
                f"'{target_column}' (yield value). "
                f"Available columns: {list(df.columns)}"
            )

        if len(df) != self._N:
            raise ValueError(
                f"Mismatch between time-series samples (N={self._N}) and target rows "
                f"(len={len(df)}). Ensure they are aligned row-wise."
            )

        target_values = df[target_column].to_numpy()
        self._y = torch.as_tensor(target_values, dtype=torch.float32)

        # Keep full DataFrame for extras; we'll expose non-target columns
        self._df = df

        # Yearly split: filter indices by harvest_year
        years = df["harvest_year"].to_numpy()
        split_lower = split.lower()

        if self.SPLIT_STRATEGY == "by_year":
            if split_lower == "train":
                year_set = set(self.TRAIN_YEARS)
            elif split_lower == "val":
                year_set = set(self.VAL_YEARS)
            elif split_lower == "test":
                year_set = set(self.TEST_YEARS)
            else:
                raise ValueError(
                    f"split must be 'train', 'val', or 'test', got {split!r}"
                )
            self._indices = np.nonzero(np.isin(years, list(year_set)))[0]
        elif self.SPLIT_STRATEGY == "within_year":
            if split_lower not in ("train", "val", "test"):
                raise ValueError(
                    "within_year split_strategy only supports split='train', 'val', or 'test'"
                )
            mask = years == self.SPLIT_YEAR
            base_idx = np.nonzero(mask)[0]

            fids = df["FID"].to_numpy()
            fid_base = fids[base_idx]

            # 1) train vs temp (val+test)
            train_idx, temp_idx = train_test_split(
                base_idx,
                train_size=self.TRAIN_FRACTION,
                random_state=self.SPLIT_SEED,
                shuffle=True,
                stratify=fid_base,
            )

            # 2) val vs test (split temp according to val_fraction)
            # val_fraction is fraction of ALL data; convert to fraction of temp
            val_frac_of_temp = self.VAL_FRACTION / (1.0 - self.TRAIN_FRACTION)

            fid_temp = fids[temp_idx]
            val_idx, test_idx = train_test_split(
                temp_idx,
                train_size=val_frac_of_temp,
                random_state=self.SPLIT_SEED,
                shuffle=True,
                stratify=fid_temp,
            )

            if split_lower == "train":
                self._indices = train_idx
            elif split_lower == "val":
                self._indices = val_idx
            else:
                self._indices = test_idx

        self._N_split = len(self._indices)

        # For regression, we conventionally say "1 class" so generic code works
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
            Tuple[Dict[str, torch.Tensor], torch.Tensor, Dict[str, Any]]
            - x: Dictionary with feature tensors:
                * Sentinel-2 features (1D array tensors): 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12'
                * Meteo features (1D array tensors): 'avg_temp', 'day_rain', 'min_temp', 'max_temp'
            - y: Yield target as scalar tensor (float32)
            - extras: Dictionary with 'coord_id', 'FID', 'harvest_year', 'crop', 'dates, 'feature_names', 'feature_groupings'
            (feature names is level 1, and feature groups is the full dictionary with different levels of grouping)
        """
        if idx < 0 or idx >= self._N_split:
            raise IndexError(
                f"Index {idx} out of range for dataset of size {self._N_split}"
            )
        real_idx = int(self._indices[idx])

        # Get variable-length sequence: (T_i, F)
        x_np = self._X[real_idx]
        T_i = x_np.shape[0]

        # Transpose to (F, T_i) to match time-last convention
        x = torch.from_numpy(x_np.T).float()  # (F, T_i)

        y = self._y[real_idx]  # scalar

        # Build extras from CSV (all columns except the target)
        row = self._df.iloc[real_idx]
        extras: Dict[str, Any] = {}
        for col in self._df.columns:
            if col == self._target_column:
                continue
            extras[col] = row[col]

        # Add dates
        dates_np = self._dates[real_idx]
        if len(dates_np) != T_i:
            raise ValueError(
                f"Mismatch: sample {idx} has {T_i} timesteps but {len(dates_np)} dates"
            )
        extras["dates"] = torch.from_numpy(dates_np).long()  # (T_i,)

        # Add any npz metadata arrays:
        #   - 1D per-sample arrays (e.g. coord_id, FID, harvest_year, crop)
        #     are indexed by `idx`
        #   - global arrays such as `feature_names` are attached as-is
        for key, arr in self._npz_metadata.items():
            if key == "feature_names":
                # Global 1D array of length F
                extras[key] = list(arr)
            elif arr.ndim == 1 and len(arr) == self._N:
                value = arr[real_idx]
                # Convert NumPy scalar types to Python scalars, leave plain strings as-is
                if isinstance(value, np.generic):
                    value = value.item()
                extras[key] = value

        # we make x such that it is similar to the feature groupings
        feature_names_extras = extras.get("feature_names", [])
        x_grouped = {
            key: torch.stack(
                [
                    x[feature_names_extras.index(feature_name)]
                    for feature_name in features
                ]
            )
            for key, features in FEATURE_GROUPINGS.items()
        }

        extras["feature_names"] = list(x_grouped.keys())
        extras["feature_groupings"] = FEATURE_GROUPINGS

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
        Returns the **maximum** sequence length across all samples.

        Note: sequences are variable-length (no padding). Each sample has its
        own actual length accessible via ``x.shape[-1]`` or ``len(extras['dates'])``.
        """
        if not hasattr(self, "_max_seq_length"):
            # Compute max length on first access (over this split's samples)
            max_len = 0
            for i in self._indices:
                max_len = max(max_len, self._X[i].shape[0])
            self._max_seq_length = max_len
        return self._max_seq_length

    @property
    def num_features(self) -> int:
        return self._F
