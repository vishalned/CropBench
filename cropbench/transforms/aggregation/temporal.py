# from typing import Any, Dict, Tuple

# import numpy as np
# import torch
# from torch.utils.data import Dataset


# class TemporalAggregationDataset(Dataset):
#     """
#     Generic temporal aggregation wrapper.

#     Wraps a dataset whose __getitem__ returns:

#         (x, y, extras)

#     and where `extras` contains a `dates` entry:

#         extras['dates'] = ...

#     The expected structure of `extras['dates']`:

#     - If `x` is a dict:
#         extras['dates']: Dict[str, 1D array-like]
#         mapping each key in x that is temporal to its date sequence.

#     - If `x` is a single tensor/array:
#         extras['dates']: 1D array-like
#         with the same length as the time dimension of x.

#     For each temporal tensor with time on the **last axis** (..., T),
#     this wrapper aggregates along that axis into **calendar-aligned buckets**,
#     replacing T with B where B depends on `freq`:

#     - freq='daily'    -> 365 buckets (one per calendar day; day-of-year 0..364)
#     - freq='weekly'   -> 52 buckets (~1 per week)
#     - freq='biweekly' -> 26 buckets (~2 weeks per bucket)
#     - freq='monthly'  -> 12 buckets (calendar months)
#     - freq='dekad'    -> 36 buckets (~10-day periods)

#     Aggregation strategy (`strategy` parameter) determines how values within
#     each bucket are combined:
#     - 'mean' (default): Average of all values in the bucket
#     - 'max': Maximum value in the bucket
#     - 'min': Minimum value in the bucket
#     - 'sum': Sum of all values in the bucket
#     - 'median': Median value in the bucket

#     Buckets with no observations are set to zero.
#     """

#     def __init__(
#         self,
#         base_dataset: Dataset,
#         freq: str = "weekly",
#         dates_key: str = "dates",
#         strategy: str = "mean",
#     ):
#         if freq not in {"daily", "weekly", "biweekly", "monthly", "dekad"}:
#             raise ValueError(
#                 f"freq must be one of 'daily', 'weekly', 'biweekly', 'monthly', 'dekad', got {freq!r}"
#             )
#         if strategy not in {"mean", "max", "min", "sum", "median"}:
#             raise ValueError(
#                 f"strategy must be one of 'mean', 'max', 'min', 'sum', 'median', got {strategy!r}"
#             )
#         self.base_dataset = base_dataset
#         self.freq = freq
#         self.dates_key = dates_key
#         self.strategy = strategy

#     def __len__(self) -> int:
#         return len(self.base_dataset)

#     @property
#     def num_classes(self) -> int:
#         """
#         Forward num_classes from the base dataset when available.
#         """
#         return self.base_dataset.num_classes

#     @property
#     def num_features(self) -> int:
#         """
#         Forward num_features from the base dataset when available.
#         Aggregation does not change the feature dimension.
#         """
#         return self.base_dataset.num_features

#     @property
#     def sequence_length(self) -> int:
#         """
#         Sequence length AFTER aggregation (number of time buckets).
#         """
#         # Fixed by freq
#         if self.freq == "daily":
#             return 365
#         if self.freq == "weekly":
#             return 52
#         if self.freq == "biweekly":
#             return 26
#         if self.freq == "monthly":
#             return 12
#         if self.freq == "dekad":
#             return 36

#     # ------------------------------------------------------------------
#     # Time bucketing helpers
#     # ------------------------------------------------------------------
#     def _to_numpy_dates(self, dates: Any) -> np.ndarray:
#         """
#         Convert a dates object (torch.Tensor, np.ndarray, list) to a numpy int64 array
#         of shape (T,) with YYYYMMDD integers.
#         """
#         if isinstance(dates, torch.Tensor):
#             dates_np = dates.detach().cpu().numpy()
#         else:
#             dates_np = np.asarray(dates)
#         return dates_np.astype(np.int64)

#     def _compute_buckets(self, dates: Any) -> Tuple[np.ndarray, int]:
#         """
#         Compute bucket indices and number of buckets for a 1D dates array.

#         Dates are integers in YYYYMMDD format (e.g., 20200115), or convertible
#         to that format.
#         """
#         dates_np = self._to_numpy_dates(dates)
#         years = dates_np // 10000
#         months = (dates_np % 10000) // 100
#         days = dates_np % 100

#         if self.freq == "monthly":
#             # Simple calendar-month bucketing: 0..11
#             bucket_indices = (months - 1).astype(np.int64)
#             num_buckets = 12
#         else:
#             # Convert to day-of-year (0..364 or 0..365 for leap years) using numpy datetime
#             date_strs = [
#                 f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
#                 for y, m, d in zip(years, months, days)
#             ]
#             dates_array = np.array(date_strs, dtype="datetime64[D]")
#             # Use year of first date as reference
#             year0 = int(str(dates_array[0])[:4])
#             year_start = np.datetime64(f"{year0:04d}-01-01")
#             day_of_year = (dates_array - year_start).astype("timedelta64[D]").astype(int)

#             if self.freq == "daily":
#                 # 365 buckets: day-of-year 0..364; clip so leap-day (365) maps to 364
#                 num_buckets = 365
#                 bucket_indices = np.clip(day_of_year, 0, num_buckets - 1).astype(np.int64)
#             elif self.freq == "weekly":
#                 width = 7
#                 num_buckets = 52
#                 bucket_indices = (day_of_year // width).astype(np.int64)
#                 bucket_indices = np.clip(bucket_indices, 0, num_buckets - 1)
#             elif self.freq == "biweekly":
#                 width = 14
#                 num_buckets = 26
#                 bucket_indices = (day_of_year // width).astype(np.int64)
#                 bucket_indices = np.clip(bucket_indices, 0, num_buckets - 1)
#             elif self.freq == "dekad":
#                 width = 10
#                 num_buckets = 36
#                 bucket_indices = (day_of_year // width).astype(np.int64)
#                 bucket_indices = np.clip(bucket_indices, 0, num_buckets - 1)
#             else:
#                 raise RuntimeError(f"Unsupported freq: {self.freq}")

#         return bucket_indices, num_buckets

#     def _aggregate_series(
#         self,
#         series: torch.Tensor,
#         dates: Any,
#     ) -> torch.Tensor:
#         """
#         Aggregate a temporal tensor along its last axis.

#         Args:
#             series: Tensor with shape (..., T) where T is time dimension.
#             dates:  1D array-like of length T with YYYYMMDD integers.

#         Returns:
#             Tensor with shape (..., B) where B is the number of buckets.
#         """
#         if series.ndim < 1:
#             raise ValueError(
#                 "TemporalAggregationDataset expects tensor with at least 1 dimension "
#                 f"(time on the last axis). Got shape {tuple(series.shape)}."
#             )

#         *prefix_dims, T = series.shape
#         if T == 0:
#             raise ValueError("Temporal dimension T is zero; cannot aggregate.")

#         bucket_indices, num_buckets = self._compute_buckets(dates)
#         if bucket_indices.shape[0] != T:
#             raise ValueError(
#                 f"Length of dates ({bucket_indices.shape[0]}) does not match "
#                 f"time dimension T ({T})."
#             )

#         # Flatten prefix dims for efficient accumulation: (N, T)
#         series_flat = series.reshape(-1, T)
#         N = series_flat.shape[0]

#         if self.strategy == "mean":
#             # Mean: accumulate sum and count, then divide
#             out_flat = torch.zeros(
#                 (N, num_buckets), dtype=series.dtype, device=series.device
#             )
#             counts_flat = torch.zeros(
#                 (N, num_buckets), dtype=torch.long, device=series.device
#             )
#             for t in range(T):
#                 b = int(bucket_indices[t])
#                 out_flat[:, b] += series_flat[:, t]
#                 counts_flat[:, b] += 1
#             # Avoid division by zero
#             counts_safe = counts_flat.clamp_min(1).to(series.dtype)
#             out_flat = out_flat / counts_safe
#             # Where count was zero (no observations), set to zero
#             mask_zero = counts_flat == 0
#             if mask_zero.any():
#                 out_flat[mask_zero] = 0.0

#         elif self.strategy == "max":
#             # Max: initialize with -inf, take max per bucket
#             out_flat = torch.full(
#                 (N, num_buckets),
#                 float("-inf"),
#                 dtype=series.dtype,
#                 device=series.device,
#             )
#             counts_flat = torch.zeros(
#                 (N, num_buckets), dtype=torch.long, device=series.device
#             )
#             for t in range(T):
#                 b = int(bucket_indices[t])
#                 out_flat[:, b] = torch.maximum(out_flat[:, b], series_flat[:, t])
#                 counts_flat[:, b] += 1
#             # Where count was zero (no observations), set to zero
#             mask_zero = counts_flat == 0
#             if mask_zero.any():
#                 out_flat[mask_zero] = 0.0

#         elif self.strategy == "min":
#             # Min: initialize with +inf, take min per bucket
#             out_flat = torch.full(
#                 (N, num_buckets),
#                 float("inf"),
#                 dtype=series.dtype,
#                 device=series.device,
#             )
#             counts_flat = torch.zeros(
#                 (N, num_buckets), dtype=torch.long, device=series.device
#             )
#             for t in range(T):
#                 b = int(bucket_indices[t])
#                 out_flat[:, b] = torch.minimum(out_flat[:, b], series_flat[:, t])
#                 counts_flat[:, b] += 1
#             # Where count was zero (no observations), set to zero
#             mask_zero = counts_flat == 0
#             if mask_zero.any():
#                 out_flat[mask_zero] = 0.0

#         elif self.strategy == "sum":
#             # Sum: just accumulate
#             out_flat = torch.zeros(
#                 (N, num_buckets), dtype=series.dtype, device=series.device
#             )
#             counts_flat = torch.zeros(
#                 (N, num_buckets), dtype=torch.long, device=series.device
#             )
#             for t in range(T):
#                 b = int(bucket_indices[t])
#                 out_flat[:, b] += series_flat[:, t]
#                 counts_flat[:, b] += 1
#             # Where count was zero (no observations), set to zero
#             mask_zero = counts_flat == 0
#             if mask_zero.any():
#                 out_flat[mask_zero] = 0.0

#         elif self.strategy == "median":
#             # Median: collect values per bucket, then compute median
#             # Group values by bucket for each feature
#             out_flat = torch.zeros(
#                 (N, num_buckets), dtype=series.dtype, device=series.device
#             )
#             counts_flat = torch.zeros(
#                 (N, num_buckets), dtype=torch.long, device=series.device
#             )
            
#             # Collect values per bucket (per feature)
#             for n in range(N):
#                 for b in range(num_buckets):
#                     # Find all timesteps that belong to this bucket
#                     mask = bucket_indices == b
#                     if mask.any():
#                         values = series_flat[n, mask]
#                         out_flat[n, b] = torch.median(values)
#                         counts_flat[n, b] = len(values)
            
#             # Where count was zero (no observations), set to zero
#             mask_zero = counts_flat == 0
#             if mask_zero.any():
#                 out_flat[mask_zero] = 0.0

#         else:
#             raise RuntimeError(f"Unsupported aggregation strategy: {self.strategy}")

#         return out_flat.reshape(*prefix_dims, num_buckets)

#     def __getitem__(self, idx: int):
#         x, y, extras = self.base_dataset[idx]

#         if self.dates_key not in extras:
#             raise KeyError(
#                 f"TemporalAggregationDataset expects extras[{self.dates_key!r}] "
#                 "to contain date information."
#             )
#         dates_meta = extras[self.dates_key]

#         # Case 1: x is a dict of temporal series
#         if isinstance(x, dict):
#             x_agg: Dict[str, torch.Tensor] = {}
#             for key, tensor in x.items():
#                 # dates_meta can be a dict[key -> dates] or a single dates array
#                 if isinstance(dates_meta, dict):
#                     dates_for_key = dates_meta.get(key)
#                     if dates_for_key is None:
#                         # No dates for this key: pass through unchanged
#                         x_agg[key] = tensor
#                     else:
#                         x_agg[key] = self._aggregate_series(tensor, dates_for_key)
#                 else:
#                     # Single dates vector shared across all keys
#                     x_agg[key] = self._aggregate_series(tensor, dates_meta)
#         else:
#             # Case 2: x is a single temporal tensor
#             x_agg = self._aggregate_series(x, dates_meta)

#         return x_agg, y, extras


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
