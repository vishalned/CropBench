"""
Generic phenology time-series dataset for CropBench.

This implements a minimal, self-contained dataset that is suitable for
time-to-event phenology prediction (e.g. maize BBCH_51, other crops,
other regions) without depending on the PhenologyProject package.

It assumes you have already preprocessed your data into:

1) A NumPy ``.npz`` file with meteorological (or other) time-series features:
   - key ``"X"``: array of shape ``(N, T, F)`` (samples, time, features)
   - optional extra 1D arrays of length ``N`` (e.g. ``field_id``, ``year``)

2) A CSV file with phenology targets for the same ``N`` samples, aligned
   row-wise with ``X``:
   - required: one column with the target value (e.g. day-of-year of a stage)
   - optional: any other metadata columns (crop name, region, station id, etc.)

The dataset returns:
    x:  torch.FloatTensor of shape (T, F)
    y:  torch.FloatTensor scalar (regression target)
    extras: dict of metadata for that sample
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
            - ``X``: 3D array with shape (N, T, F)
            - optional extra 1D arrays of length N (e.g. field_id, year, crop_name)

    phenology_csv_path:
        Path to a CSV file with N rows (one per sample). Must contain the
        target column and may contain additional metadata columns.

    target_column:
        Name of the column in the CSV that contains the target value
        (e.g. DOY of a phenological stage).

    aggregate:
        Optional temporal aggregation applied *after* loading ``X``:
        - ``None`` (default): no aggregation, keep original time resolution.
        - ``"week"`` / ``"weekly"``: aggregate consecutive 7-step windows by mean.
    """

    meteo_npz_path: str
    phenology_csv_path: str
    target_column: str = "target_doy"
    aggregate: Optional[str] = None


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
                f"Meteo npz file '{meteo_path}' must contain an array 'X' "
                f"with shape (N, T, F)."
            )

        X = npz["X"]
        if X.ndim != 3:
            raise ValueError(
                f"Expected X to have shape (N, T, F), got array with shape {X.shape}"
            )

        self._X = torch.as_tensor(X, dtype=torch.float32)
        self._N, self._T, self._F = self._X.shape

        # Optional aggregation (e.g. weekly means) to make sequences shorter.
        # This is a light-weight, generic aggregation that assumes uniform steps.
        if config.aggregate is not None:
            agg = str(config.aggregate).lower().strip()
            if agg in {"week", "weekly"}:
                self._X = self._aggregate_weekly_mean(self._X)
                self._N, self._T, self._F = self._X.shape
            else:
                raise ValueError(
                    f"Unsupported aggregate='{config.aggregate}'. Supported: None, 'week'."
                )

        # Store any additional metadata arrays from the npz (field_id, year, etc.)
        self._npz_metadata: Dict[str, np.ndarray] = {
            k: v for k, v in npz.items() if k != "X"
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

    @staticmethod
    def _aggregate_weekly_mean(X: torch.Tensor) -> torch.Tensor:
        """
        Aggregate (N, T, F) into weekly means -> (N, ceil(T/7), F).

        Uses mean pooling over consecutive 7-step windows. If the final window
        has fewer than 7 steps, it is aggregated by mean over the remaining steps
        (no zero-padding).
        """
        if X.dim() != 3:
            raise ValueError(f"Expected X to be (N, T, F), got shape {tuple(X.shape)}")
        N, T, Fdim = X.shape
        if T == 0:
            return X

        n_full = T // 7
        rem = T % 7

        parts = []
        if n_full > 0:
            full = X[:, : n_full * 7, :].reshape(N, n_full, 7, Fdim).mean(dim=2)
            parts.append(full)
        if rem > 0:
            last = X[:, n_full * 7 :, :].mean(dim=1, keepdim=True)
            parts.append(last)

        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=1)

    # ------------------------------------------------------------------
    # BaseCropDataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._N

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if idx < 0 or idx >= self._N:
            raise IndexError(f"Index {idx} out of range for dataset of size {self._N}")

        x = self._X[idx]          # (T, F)
        y = self._y[idx]          # scalar

        # Build extras from phenology CSV (all columns except the target)
        row = self._df.iloc[idx]
        extras: Dict[str, Any] = {}
        for col in self._df.columns:
            if col == self.config.target_column:
                continue
            extras[col] = row[col]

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
        return self._T

    @property
    def num_features(self) -> int:
        return self._F
