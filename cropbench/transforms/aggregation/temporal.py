from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class TemporalAggregationDataset(Dataset):
    """
    Generic temporal aggregation wrapper.

    Wraps a dataset whose __getitem__ returns:

        (x, y, extras)

    and where `extras` contains a `dates` entry:

        extras['dates'] = ...

    The expected structure of `extras['dates']`:

    - If `x` is a dict:
        extras['dates']: Dict[str, 1D array-like]
        mapping each key in x that is temporal to its date sequence.

    - If `x` is a single tensor/array:
        extras['dates']: 1D array-like
        with the same length as the time dimension of x.

    For each temporal tensor with time on the **last axis** (..., T),
    this wrapper aggregates along that axis into **calendar-aligned buckets**,
    replacing T with B where B depends on `freq`:

    - freq='daily'    -> 365 buckets (one per calendar day; day-of-year 0..364)
    - freq='weekly'   -> 52 buckets (~1 per week)
    - freq='biweekly' -> 26 buckets (~2 weeks per bucket)
    - freq='monthly'  -> 12 buckets (calendar months)
    - freq='dekad'    -> 36 buckets (~10-day periods)

    Aggregation strategy (`strategy` parameter) determines how values within
    each bucket are combined:
    - 'mean' (default): Average of all values in the bucket
    - 'max': Maximum value in the bucket
    - 'min': Minimum value in the bucket
    - 'sum': Sum of all values in the bucket
    - 'median': Median value in the bucket

    Buckets with no observations are set to zero.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        freq: str = "weekly",
        dates_key: str = "dates",
        strategy: str = "mean",
    ):
        if freq not in {"daily", "weekly", "biweekly", "monthly", "dekad"}:
            raise ValueError(
                f"freq must be one of 'daily', 'weekly', 'biweekly', 'monthly', 'dekad', got {freq!r}"
            )
        if strategy not in {"mean", "max", "min", "sum", "median"}:
            raise ValueError(
                f"strategy must be one of 'mean', 'max', 'min', 'sum', 'median', got {strategy!r}"
            )
        self.base_dataset = base_dataset
        self.freq = freq
        self.dates_key = dates_key
        self.strategy = strategy

    def __len__(self) -> int:
        return len(self.base_dataset)

    @property
    def num_classes(self) -> int:
        """
        Forward num_classes from the base dataset when available.
        """
        return self.base_dataset.num_classes

    @property
    def num_features(self) -> int:
        """
        Forward num_features from the base dataset when available.
        Aggregation does not change the feature dimension.
        """
        return self.base_dataset.num_features

    @property
    def sequence_length(self) -> int:
        """
        Sequence length AFTER aggregation (number of time buckets).
        """
        # Fixed by freq
        if self.freq == "daily":
            return 365
        if self.freq == "weekly":
            return 52
        if self.freq == "biweekly":
            return 26
        if self.freq == "monthly":
            return 12
        if self.freq == "dekad":
            return 36

    # ------------------------------------------------------------------
    # Time bucketing helpers
    # ------------------------------------------------------------------
    def _to_numpy_dates(self, dates: Any) -> np.ndarray:
        """
        Convert a dates object (torch.Tensor, np.ndarray, list) to a numpy int64 array
        of shape (T,) with YYYYMMDD integers.
        """
        if isinstance(dates, torch.Tensor):
            dates_np = dates.detach().cpu().numpy()
        else:
            dates_np = np.asarray(dates)
        return dates_np.astype(np.int64)

    def _compute_buckets(self, dates: Any) -> Tuple[np.ndarray, int]:
