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

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import torch

from .base import BaseCropDataset


@dataclass
class PhenologyTimeSeriesConfig:
    """
    Configuration for a generic phenology time-series dataset.

    Attributes
    ----------
    meteo_npz_path:
        Path to a ``.npz`` file containing:
            - ``X``: object array of length N, where each element is a (T, F) array
              (all sequences truncated to common length T)
            - ``dates``: object array of length N, where each element is a (T,) array
            - optional extra 1D arrays of length N (e.g. field_id, year, crop_name)

    phenology_csv_path:
        Path to a CSV file with N rows (one per sample). Must contain the
        target column and may contain additional metadata columns.

    target_column:
        Name of the column in the CSV that contains the target value
        (e.g. DOY of a phenological stage).
    """

    meteo_npz_path: str
    phenology_csv_path: str
    target_column: str = "target_doy"


class PhenologyTimeSeriesDataset(BaseCropDataset):
    """
    Generic phenology time-series dataset for CropBench.

    - Works for maize or any other crop / region as long as you provide
      appropriately preprocessed ``X`` and phenology targets.
    - Treats the problem as regression (e.g. predict DOY or index of a stage).
    """

    def __init__(self, config: PhenologyTimeSeriesConfig) -> None:
        self.config = config

        # ------------------------------------------------------------------
        # Load time-series features from .npz
        # ------------------------------------------------------------------
        meteo_path = Path(config.meteo_npz_path)
        if not meteo_path.is_file():
            raise FileNotFoundError(f"Meteo npz file not found: {meteo_path}")

        # allow_pickle=True is needed because metadata arrays (e.g. crop_name)
        # may be stored as object/string arrays in the .npz file.
        npz = np.load(meteo_path, allow_pickle=True)
        if "X" not in npz:
            raise KeyError(
                f"Meteo npz file '{meteo_path}' must contain an object array 'X' "
                f"where each element is a (T_i, F) array (variable-length sequences)."
            )

        X = npz["X"]
        if X.dtype != object:
            raise ValueError(
                f"Expected X to be an object array (variable-length sequences), "
                f"got dtype {X.dtype}. Please regenerate the NPZ file with the updated preprocessing."
            )
        
        self._N = len(X)
        if self._N == 0:
            raise ValueError("X array is empty")
        
        # Infer F from first sample
        first_sample = X[0]
        if first_sample.ndim != 2:
            raise ValueError(
                f"Expected each X[i] to have shape (T_i, F), got shape {first_sample.shape}"
            )
        self._F = first_sample.shape[1]
        
        # Store as object array (will convert to tensors in __getitem__)
        self._X = X

        # Store dates array (object array of variable-length date arrays)
        if "dates" not in npz:
            raise KeyError(
                f"NPZ file '{meteo_path}' must contain a 'dates' array. "
                "Please regenerate the NPZ file with the updated preprocessing."
            )
        self._dates = npz["dates"]
        if len(self._dates) != self._N:
            raise ValueError(
                f"Mismatch: X has {self._N} samples but dates has {len(self._dates)}"
            )

        # Store any additional metadata arrays from the npz (field_id, year, etc.)
        self._npz_metadata: Dict[str, np.ndarray] = {
            k: v for k, v in npz.items() if k not in ["X", "dates"]
        }

        # ------------------------------------------------------------------
        # Load phenology targets from CSV
        # ------------------------------------------------------------------
        csv_path = Path(config.phenology_csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Phenology CSV file not found: {csv_path}")

        df = pd.read_csv(csv_path)
        if config.target_column not in df.columns:
            raise KeyError(
                f"Phenology CSV '{csv_path}' must contain column "
                f"'{config.target_column}' (target value). "
                f"Available columns: {list(df.columns)}"
            )

        if len(df) != self._N:
            raise ValueError(
                f"Mismatch between time-series samples (N={self._N}) and phenology rows "
                f"(len={len(df)}). Ensure they are aligned row-wise."
            )

        target_values = df[config.target_column].to_numpy()
        self._y = torch.as_tensor(target_values, dtype=torch.float32)

        # Keep the full DataFrame for extras; we'll expose non-target columns
        self._df = df

        # For regression we conventionally say "1 class" so generic code works
        self._num_classes: Optional[int] = 1


    # ------------------------------------------------------------------
    # BaseCropDataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._N

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if idx < 0 or idx >= self._N:
            raise IndexError(f"Index {idx} out of range for dataset of size {self._N}")

        # Get sequence: (T, F) - all sequences are truncated to common length T
        x_np = self._X[idx]
        T = x_np.shape[0]
        
        # Transpose to (F, T) to match time-last convention
        x = torch.from_numpy(x_np.T).float()  # (F, T)
        
        y = self._y[idx]  # scalar

        # Build extras from phenology CSV (all columns except the target)
        row = self._df.iloc[idx]
        extras: Dict[str, Any] = {}
        for col in self._df.columns:
            if col == self.config.target_column:
                continue
            extras[col] = row[col]

        # Add dates
        dates_np = self._dates[idx]
        if len(dates_np) != T:
            raise ValueError(
                f"Mismatch: sample {idx} has {T} timesteps but {len(dates_np)} dates"
            )
        extras["dates"] = torch.from_numpy(dates_np).long()  # (T,)

        # Add any npz 1D metadata arrays (e.g. field_id, year, crop_name) if present
        for key, arr in self._npz_metadata.items():
            if arr.ndim == 1 and len(arr) == self._N:
                value = arr[idx]
                # Safely convert NumPy scalar types to Python scalars, but leave
                # plain Python strings / objects as-is.
                if isinstance(value, np.generic):
                    value = value.item()
                extras[key] = value

        return x, y, extras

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
        if not hasattr(self, '_seq_length'):
            # All sequences should have the same length after truncation
            self._seq_length = self._X[0].shape[0]
        return self._seq_length

    @property
    def num_features(self) -> int:
        return self._F
