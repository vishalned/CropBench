import numpy as np
from typing import Tuple
from torch.utils.data import Dataset


def collect_sequences(ds: Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Helper for sequence models like GDD that operate on (T, F) arrays."""
    X_list, y_list = [], []
    for x, y, _ in ds:
        # since x is a dict for now we just take the first one
        x = next(iter(x.values()))
        # now x is a tensor of shape (C, T)
        X_list.append(x.numpy().T)
        y_list.append(y.item())
    return np.array(X_list), np.array(y_list)


def collect_years_and_targets(
    ds: Dataset, year_key: str = "year"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Helper for year-trend baselines that fit y ≈ a + b * year.

    Extracts a 1D array of years from extras[year_key] and a 1D array of targets.
    """
    years, targets = [], []
    for _, y, extras in ds:
        if year_key not in extras:
            raise KeyError(f"extras does not contain required key '{year_key}'")
        years.append(extras[year_key])
        targets.append(y.item())
    return np.asarray(years, dtype=np.float64), np.asarray(targets, dtype=np.float64)
