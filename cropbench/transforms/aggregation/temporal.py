from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class TemporalAggregationDataset(Dataset):
    """
    Temporal aggregation wrapper for (x, y, extras) datasets.

    Assumes:
      - base_dataset[idx] -> (x, y, extras)
      - extras[dates_key] holds dates:
          * if x is a dict: dict[key -> 1D dates array]
          * if x is a tensor: single 1D dates array
      - time is on the last axis of each temporal tensor (..., T)

    Aggregates along time into fixed calendar buckets, using mean:
      - daily    -> 365 buckets
      - weekly   -> 52
      - biweekly -> 26
      - monthly  -> 12
      - dekad    -> 36
    """

    def __init__(
        self,
        base_dataset: Dataset,
        freq: str = "weekly",
        dates_key: str = "dates",
    ):
        self.base_dataset = base_dataset
        self.freq = freq
        self.dates_key = dates_key

    def __len__(self) -> int:
        return len(self.base_dataset)

    @property
    def num_classes(self) -> int:
        return self.base_dataset.num_classes

    @property
    def num_features(self) -> int:
        return self.base_dataset.num_features

    @property
    def sequence_length(self) -> int:
        """
        Sequence length AFTER aggregation (number of time buckets).
        """
        match self.freq:
            case "daily":
                return 365
            case "weekly":
                return 52
            case "biweekly":
                return 26
            case "monthly":
                return 12
            case "dekad":
                return 36
            case _:
                # Fallback: leave unchanged
                return self.base_dataset.sequence_length

    def _to_numpy_dates(self, dates: Any) -> np.ndarray:
        if isinstance(dates, torch.Tensor):
            dates_np = dates.detach().cpu().numpy()
        else:
            dates_np = np.asarray(dates)
        return dates_np.astype(np.int64)

    def _compute_buckets(self, dates: Any) -> Tuple[np.ndarray, int]:
        dates_np = self._to_numpy_dates(dates)
        years = dates_np // 10000
        months = (dates_np % 10000) // 100
        days = dates_np % 100

        # Monthly is simple: no day-of-year needed
        if self.freq == "monthly":
            bucket_indices = (months - 1).astype(np.int64)
            num_buckets = 12
            return bucket_indices, num_buckets

        # For other freqs, compute day-of-year
        date_strs = [
            f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
            for y, m, d in zip(years, months, days)
        ]
        dates_array = np.array(date_strs, dtype="datetime64[D]")
        year0 = int(str(dates_array[0])[:4])
        year_start = np.datetime64(f"{year0:04d}-01-01")
        day_of_year = (dates_array - year_start).astype("timedelta64[D]").astype(int)

        match self.freq:
            case "daily":
                num_buckets = 365
                bucket_indices = np.clip(day_of_year, 0, num_buckets - 1).astype(np.int64)
            case "weekly":
                num_buckets = 52
                bucket_indices = (day_of_year // 7).clip(0, num_buckets - 1).astype(np.int64)
            case "biweekly":
                num_buckets = 26
                bucket_indices = (day_of_year // 14).clip(0, num_buckets - 1).astype(np.int64)
            case "dekad":
                num_buckets = 36
                bucket_indices = (day_of_year // 10).clip(0, num_buckets - 1).astype(np.int64)
            case _:
                # No aggregation: single bucket
                num_buckets = 1
                bucket_indices = np.zeros_like(day_of_year, dtype=np.int64)

        return bucket_indices, num_buckets

    def _aggregate_series(self, series: torch.Tensor, dates: Any) -> torch.Tensor:
        """
        Mean aggregation along last axis: (..., T) -> (..., B)
        """
        *prefix_dims, T = series.shape
        bucket_indices, num_buckets = self._compute_buckets(dates)

        series_flat = series.reshape(-1, T)             # (N, T)
        N = series_flat.shape[0]

        out_flat = torch.zeros(
            (N, num_buckets), dtype=series.dtype, device=series.device
        )
        counts_flat = torch.zeros(
            (N, num_buckets), dtype=torch.long, device=series.device
        )

        for t, b in enumerate(bucket_indices):
            b_int = int(b)
            out_flat[:, b_int] += series_flat[:, t]
            counts_flat[:, b_int] += 1

        counts_safe = counts_flat.clamp_min(1).to(series.dtype)
        out_flat = out_flat / counts_safe
        out_flat[counts_flat == 0] = 0.0

        return out_flat.reshape(*prefix_dims, num_buckets)

    def __getitem__(self, idx: int):
        x, y, extras = self.base_dataset[idx]
        dates_meta = extras[self.dates_key]

        x_agg: Dict[str, torch.Tensor] = {}
        for key, tensor in x.items():
            if isinstance(dates_meta, dict):
                dates_for_key = dates_meta.get(key)
                if dates_for_key is None:
                    raise ValueError(f"Dates for key {key} are not found in dates_meta")
                    # x_agg[key] = tensor
                else:
                    x_agg[key] = self._aggregate_series(tensor, dates_for_key)
            else:
                x_agg[key] = self._aggregate_series(tensor, dates_meta)

        return x_agg, y, extras
