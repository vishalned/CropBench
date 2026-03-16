from typing import Any, Dict, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


class TemporalAggregationDataset(Dataset):
    """
    Temporal aggregation wrapper that maps source sequences to fixed calendar buckets.
    Supports expansion (e.g., len 10 -> len 52) by placing data in specific buckets
    and leaving others as zeros.
    """

    def __init__(
        self,
        dataset: Dataset,
        freq: str = "weekly",
        dates_key: str = "dates",
    ):
        self._dataset = dataset
        self.freq = freq
        self.dates_key = dates_key

    def __len__(self) -> int:
        return len(self._dataset)

    @property
    def num_classes(self) -> int:
        return self._dataset.num_classes

    @property
    def num_features(self) -> int:
        return self._dataset.num_features

    @property
    def sequence_length(self) -> int:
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
                return self._dataset.sequence_length

    def _to_numpy_dates(self, dates: Any) -> np.ndarray:
        if isinstance(dates, torch.Tensor):
            dates_np = dates.detach().cpu().numpy()
        else:
            dates_np = np.asarray(dates)
        return dates_np.astype(np.int64)

    def _pad_to_length(self, series: torch.Tensor, target_len: int) -> torch.Tensor:
        """
        Pad a temporal series (...) from length T to target_len along the last axis
        using zeros. If already target_len, return as-is.
        """
        *prefix_dims, T = series.shape
        if T >= target_len:
            return series
        pad_len = target_len - T
        # pad format is (last_dim_right, last_dim_left, second_last_right, ...)
        return torch.nn.functional.pad(series, (0, pad_len))

    def _compute_buckets(self, dates: Any) -> Tuple[np.ndarray, int]:
        dates_np = self._to_numpy_dates(dates)
        years = dates_np // 10000
        months = (dates_np % 10000) // 100
        days = dates_np % 100

        if self.freq == "monthly":
            bucket_indices = (months - 1).astype(np.int64)
            return bucket_indices, 12

        # Compute DOY for calendar-based frequencies
        date_strs = [
            f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
            for y, m, d in zip(years, months, days)
        ]
        dates_array = np.array(date_strs, dtype="datetime64[D]")

        # We assume the year of the first date in the sequence is the reference
        year0 = int(str(dates_array[0])[:4])
        year_start = np.datetime64(f"{year0:04d}-01-01")
        day_of_year = (dates_array - year_start).astype("timedelta64[D]").astype(int)

        match self.freq:
            case "daily":
                num_buckets, divisor = 365, 1
            case "weekly":
                num_buckets, divisor = 52, 7
            case "biweekly":
                num_buckets, divisor = 26, 14
            case "dekad":
                num_buckets, divisor = 36, 10
            case _:
                return np.zeros_like(day_of_year, dtype=np.int64), 1

        bucket_indices = (
            (day_of_year // divisor).clip(0, num_buckets - 1).astype(np.int64)
        )
        return bucket_indices, num_buckets

    def _aggregate_all(
        self, series: torch.Tensor, dates_raw: Any
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Maps (..., T) features and (T,) dates into (..., num_buckets) and (num_buckets,).
        """
        *prefix_dims, T = series.shape
        bucket_indices, num_buckets = self._compute_buckets(dates_raw)
        dates_np = self._to_numpy_dates(dates_raw)

        # 1. Aggregate Features
        series_flat = series.reshape(-1, T)
        N = series_flat.shape[0]

        out_flat = torch.zeros(
            (N, num_buckets), dtype=series.dtype, device=series.device
        )
        counts_flat = torch.zeros(
            (N, num_buckets), dtype=torch.long, device=series.device
        )

        # 2. Map Dates
        # We'll store representative dates for each bucket
        agg_dates = np.zeros(num_buckets, dtype=np.int64)
        dates_filled = np.zeros(num_buckets, dtype=bool)

        for t, b in enumerate(bucket_indices):
            b_int = int(b)
            out_flat[:, b_int] += series_flat[:, t]
            counts_flat[:, b_int] += 1

            if not dates_filled[b_int]:
                agg_dates[b_int] = dates_np[t]
                dates_filled[b_int] = True

        # Mean aggregation: only divide where we have data
        mask = counts_flat > 0
        out_flat[mask] = out_flat[mask] / counts_flat[mask].to(series.dtype)

        final_series = out_flat.reshape(*prefix_dims, num_buckets)
        final_dates = torch.from_numpy(agg_dates).long()

        return final_series, final_dates

    def __getitem__(self, idx: int):
        x, y, extras = self._dataset[idx]
        dates_meta = extras[self.dates_key]

        # Special case: just pad to max sequence length, no calendar bucketing
        if self.freq == "pad":
            target_len = self.sequence_length  # uses base dataset's max length

            x_padded: Dict[str, torch.Tensor] = {}

            if isinstance(dates_meta, dict):
                new_dates_dict = {}
                for key, tensor in x.items():
                    # tensor: (..., T)
                    # T = tensor.shape[-1]
                    padded = self._pad_to_length(tensor, target_len)
                    x_padded[key] = padded

                    dates_for_key = dates_meta.get(key)
                    if dates_for_key is None:
                        raise ValueError(f"Dates for key {key} not found")
                    # pad dates with zeros to length target_len
                    if isinstance(dates_for_key, torch.Tensor):
                        d = dates_for_key
                    else:
                        d = torch.as_tensor(dates_for_key, dtype=torch.long)
                    if d.numel() < target_len:
                        pad_len = target_len - d.numel()
                        d = torch.nn.functional.pad(
                            d, (0, pad_len)
                        )  # zeros for missing
                    new_dates_dict[key] = d
                extras[self.dates_key] = new_dates_dict
            else:
                # shared dates across all features
                # pad dates once and reuse
                if isinstance(dates_meta, torch.Tensor):
                    d = dates_meta
                else:
                    d = torch.as_tensor(dates_meta, dtype=torch.long)
                if d.numel() < target_len:
                    pad_len = target_len - d.numel()
                    d = torch.nn.functional.pad(d, (0, pad_len))
                extras[self.dates_key] = d

                for key, tensor in x.items():
                    x_padded[key] = self._pad_to_length(tensor, target_len)

            return x_padded, y, extras

        else:
            x_agg: Dict[str, torch.Tensor] = {}
            if isinstance(dates_meta, dict):
                new_dates_dict = {}
                for key, tensor in x.items():
                    dates_for_key = dates_meta.get(key)
                    if dates_for_key is None:
                        raise ValueError(f"Dates for key {key} not found")
                    agg_tensor, agg_dates = self._aggregate_all(tensor, dates_for_key)
                    x_agg[key] = agg_tensor
                    new_dates_dict[key] = agg_dates
                extras[self.dates_key] = new_dates_dict
            else:
                # shared dates across all modalities
                # aggregate dates once (all keys share the same buckets/dates)
                any_key = next(iter(x.keys()))
                _, agg_dates = self._aggregate_all(x[any_key], dates_meta)
                extras[self.dates_key] = agg_dates
                for key, tensor in x.items():
                    agg_tensor, _ = self._aggregate_all(tensor, dates_meta)
                    x_agg[key] = agg_tensor
            return x_agg, y, extras

    
