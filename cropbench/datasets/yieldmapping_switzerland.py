"""
Yield mapping time-series dataset for Switzerland (cereals and winter wheat).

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

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import torch

from .base import BaseCropDataset


@dataclass
class YieldMappingConfig:
    """
    Configuration for the Swiss yield mapping time-series dataset.

    Attributes
    ----------
    npz_path:
        Path to a ``.npz`` file containing:
            - ``X``: object array of length N, where each element is a (T_i, F) array
            - ``dates``: object array of length N, where each element is a (T_i,) array
            - optional extra 1D arrays of length N (e.g. coord_id, FID, harvest_year)

    targets_csv_path:
        Path to a CSV file with N rows (one per sample). Must contain the
        yield column and may contain additional metadata columns.

    target_column:
        Name of the column in the CSV that contains the yield value
        (e.g. ``yield``). This is treated as a regression target.
    """

    npz_path: str
    targets_csv_path: str
    target_column: str = "yield"


class YieldMappingDataset(BaseCropDataset):
    """
    Pixel-level yield mapping dataset for cereals / winter wheat in Switzerland.

    This is a regression dataset: predict pixel-level yield from S2-based
    time-series features (optionally including weather covariates, depending
    on how the preprocessing was done).
    """

    def __init__(self, config: YieldMappingConfig) -> None:
        self.config = config

        # ------------------------------------------------------------------
        # Load time-series features from .npz
        # ------------------------------------------------------------------
        npz_path = Path(config.npz_path)
        if not npz_path.is_file():
            raise FileNotFoundError(f"Yieldmapping npz file not found: {npz_path}")

        # allow_pickle=True because some metadata arrays may be object/string
        npz = np.load(npz_path, allow_pickle=True)
        if "X" not in npz:
            raise KeyError(
                f"Yieldmapping npz file '{npz_path}' must contain an object array 'X' "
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
        
        # Store as list of numpy arrays (will convert to tensors in __getitem__)
        self._X = X

        # Store dates array (object array of variable-length date arrays)
        if "dates" not in npz:
            raise KeyError(
                f"NPZ file '{npz_path}' must contain a 'dates' array. "
                "Please regenerate the NPZ file with the updated preprocessing."
            )
        self._dates = npz["dates"]
        if len(self._dates) != self._N:
            raise ValueError(
                f"Mismatch: X has {self._N} samples but dates has {len(self._dates)}"
            )
        
        # Store any additional metadata arrays from the npz (coord_id, FID, etc.)
        # Note: this may include 1D per-sample arrays (length N) as well as
        # global metadata such as `feature_names` (length F).
        self._npz_metadata: Dict[str, np.ndarray] = {
            k: v for k, v in npz.items() if k not in ["X", "dates"]
        }

        # ------------------------------------------------------------------
        # Load yield targets from CSV
        # ------------------------------------------------------------------
        csv_path = Path(config.targets_csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Yieldmapping targets CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        if config.target_column not in df.columns:
            raise KeyError(
                f"Targets CSV '{csv_path}' must contain column "
                f"'{config.target_column}' (yield value). "
                f"Available columns: {list(df.columns)}"
            )

        if len(df) != self._N:
            raise ValueError(
                f"Mismatch between time-series samples (N={self._N}) and target rows "
                f"(len={len(df)}). Ensure they are aligned row-wise."
            )

        target_values = df[config.target_column].to_numpy()
        self._y = torch.as_tensor(target_values, dtype=torch.float32)

        # Keep full DataFrame for extras; we'll expose non-target columns
        self._df = df

        # For regression, we conventionally say "1 class" so generic code works
        self._num_classes: Optional[int] = 1

    # ------------------------------------------------------------------
    # BaseCropDataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._N

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if idx < 0 or idx >= self._N:
            raise IndexError(f"Index {idx} out of range for dataset of size {self._N}")

        # Get variable-length sequence: (T_i, F)
        x_np = self._X[idx]
        T_i = x_np.shape[0]
        
        # Transpose to (F, T_i) to match time-last convention
        x = torch.from_numpy(x_np.T).float()  # (F, T_i)
        
        y = self._y[idx]  # scalar

        # Build extras from CSV (all columns except the target)
        row = self._df.iloc[idx]
        extras: Dict[str, Any] = {}
        for col in self._df.columns:
            if col == self.config.target_column:
                continue
            extras[col] = row[col]

        # Add dates
        dates_np = self._dates[idx]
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
                value = arr[idx]
                # Convert NumPy scalar types to Python scalars, leave plain strings as-is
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
        Returns the **maximum** sequence length across all samples.

        Note: sequences are variable-length (no padding). Each sample has its
        own actual length accessible via ``x.shape[-1]`` or ``len(extras['dates'])``.
        """
        if not hasattr(self, '_max_seq_length'):
            # Compute max length on first access (iterate through all samples)
            max_len = 0
            for i in range(self._N):
                max_len = max(max_len, self._X[i].shape[0])
            self._max_seq_length = max_len
        return self._max_seq_length

    @property
    def num_features(self) -> int:
        return self._F

