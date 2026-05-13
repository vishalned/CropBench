"""
BreizhCrop Dataset Wrapper

This module wraps the existing BreizhCrop dataset class to make it compatible
with the CropBench framework.
"""

from typing import Optional
import torch
import numpy as np
from torch.utils.data import ConcatDataset

from .base import BaseCropDataset

import breizhcrops as bzh

# we only consider l2a data for now
FEATURE_GROUPINGS = {
    "sentinel2": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"],
}


def _make_breizhcrops_transform_with_dates(
    level: str, sequencelength: Optional[int] = None
):
    """
    Custom transform for breizhcrops.BreizhCrops that preserves DOA (date of acquisition).

    Assumes the input x has columns defined by the SELECTED_BANDS used in the
    original breizhcrops implementation.

    For L2A (default in this wrapper), SELECTED_BANDS are:
        ['doa','B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12','CLD','EDG','SAT']

    For L1C:
        ['B1','B2','B3','B4','B5','B6','B7','B8','B8A','B9','B10','B11','B12',
         'QA10','QA20','QA60','doa']

    Args:
        level: Processing level ('L1C' or 'L2A')
        sequencelength: Target sequence length. If None, returns raw variable-length
                        sequences without sampling. If int, samples to that length
                        (default: None).
    """
    if level == "L2A":
        bands = [
            "doa",
            "B2",
            "B3",
            "B4",
            "B5",
            "B6",
            "B7",
            "B8",
            "B8A",
            "B11",
            "B12",
            "CLD",
            "EDG",
            "SAT",
        ]
        feature_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    elif level == "L1C":
        bands = [
            "B1",
            "B2",
            "B3",
            "B4",
            "B5",
            "B6",
            "B7",
            "B8",
            "B8A",
            "B9",
            "B10",
            "B11",
            "B12",
            "QA10",
            "QA20",
            "QA60",
            "doa",
        ]
        feature_bands = [
            "B1",
            "B2",
            "B3",
            "B4",
            "B5",
            "B6",
            "B7",
            "B8",
            "B8A",
            "B9",
            "B10",
            "B11",
            "B12",
        ]
    else:
        raise ValueError(f"Unsupported level for BreizhCrops transform: {level!r}")

    doa_idx = bands.index("doa")
    feature_idxs = np.array([bands.index(b) for b in feature_bands], dtype=int)

    def transform(x: np.ndarray):
        """
        Args:
            x: numpy array of shape (T, F_full) including DOA column.

        Returns:
            (feats_tensor, dates_tensor) where:
                feats_tensor: (C_features, T) float32  (time last)
                dates_tensor: (T,) int64 in YYYYMMDD format
                T is sequencelength if provided, else raw length
        """
        # Extract DOA in ns and feature subset
        doa_ns = x[:, doa_idx].astype("int64")  # datetime64[ns] encoded as int
        feats = x[:, feature_idxs] * 1e-4  # scale reflectances to 0–1

        T_raw = feats.shape[0]

        # If sequencelength is None, return raw data without sampling
        if sequencelength is None:
            feats_sel = feats  # (T_raw, C_features)
            doa_sel_ns = doa_ns
        else:
            # Sample to fixed length
            replace = T_raw < sequencelength
            idxs = np.random.choice(T_raw, sequencelength, replace=replace)
            idxs.sort()
            feats_sel = feats[idxs]  # (sequencelength, C_features)
            doa_sel_ns = doa_ns[idxs]

        # Convert ns timestamps to YYYYMMDD integers
        days = doa_sel_ns.astype("datetime64[ns]").astype("datetime64[D]")
        date_strs = days.astype(str)
        dates_int = np.array(
            [int(s.replace("-", "")) for s in date_strs], dtype=np.int64
        )

        import torch

        # Return with time on the last axis: (C_features, T)
        feats_t = torch.from_numpy(feats_sel.T).float()
        dates_t = torch.from_numpy(dates_int).long()
        return feats_t, dates_t

    return transform


class BreizhCropDataset(BaseCropDataset):
    """
    BreizhCrop dataset that combines multiple regions (2017-2018).

    This class combines multiple regions and provides train/val/test splits
    following the BreizhCrop convention:
    - Train: frh01 + frh02
    - Val: frh03
    - Test: frh04

    Args:
        level: Processing level (default: 'L2A')
        root_dir: Root directory for data (optional, passed to breizhcrops)
        preload_ram: Whether to preload data into RAM (optional)
        sequencelength: Target sequence length for sampling. If None, returns raw
                        variable-length sequences. If int, samples to that length
                        (default: None). Passed to the custom transform. (the original authors used 45)
        **kwargs: Additional arguments passed to breizhcrops.BreizhCrops
    """

    # # Crop class names (13 classes)
    # CLASS_NAMES = [
    #     "barley",
    #     "wheat",
    #     "rapeseed",
    #     "corn",
    #     "fodder",
    #     "fallow",
    #     "misc.",
    #     "orchards",
    #     "cereals",
    #     "perm. meadow",
    #     "sprotein crops",
    #     "temp. meadows",
    #     "vegetables",
    # ]

    # Crop class names (9 classes)
    CLASS_NAMES = [
        "barley", 
        "wheat", 
        "rapeseed", 
        "corn",
        "sunflower", 
        "orchards", 
        "nuts", 
        "permanent meadows",
        "temporary meadows"
    ]

    def __init__(
        self,
        level: str = "L2A",
        split: str = "train",
        root_dir: Optional[str] = None,
        preload_ram: bool = False,
        sequencelength: Optional[int] = None,
        **kwargs,
    ):
        # Initialize individual region datasets
        self.root_dir = root_dir
        init_kwargs = {"level": level, **kwargs}
        if root_dir is not None:
            init_kwargs["root"] = root_dir
        if preload_ram:
            init_kwargs["preload_ram"] = preload_ram

        # Use a transform that preserves DOA/dates.
        init_kwargs["transform"] = _make_breizhcrops_transform_with_dates(
            level=level, sequencelength=sequencelength
        )

        frh01 = bzh.BreizhCrops("frh01", **init_kwargs)
        frh02 = bzh.BreizhCrops("frh02", **init_kwargs)
        frh03 = bzh.BreizhCrops("frh03", **init_kwargs)
        frh04 = bzh.BreizhCrops("frh04", **init_kwargs)

        # Create splits following BreizhCrop convention
        train_dataset = ConcatDataset([frh01, frh02])
        val_dataset = frh03
        test_dataset = frh04

        split_map = {
            "train": train_dataset,
            "val": val_dataset,
            "test": test_dataset,
        }
        if split not in split_map:
            raise ValueError(
                f"Unknown split: {split}. Must be 'train', 'val', or 'test'"
            )

        self._split = split
        self._dataset = split_map[split]

        # Cache properties
        self._num_classes = None
        self._sequence_length = None
        self._num_features = None

    def __len__(self) -> int:
        """Return the number of samples in the selected split."""
        return len(self._dataset)

    def __getitem__(self, idx: int):
        """
        Get a single sample from the dataset.

        Returns:
            Tuple of (x_grouped, y, extras) where:
            - x_grouped: Dictionary with feature tensors:
                * Sentinel-2 features (1D array tensors): 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'
            - y: Crop type label as integer tensor (7 classes)
            - extras: Dictionary with 'field_id' and 'date' keys.
                       'field_id' is the field id of the sample.
                       'date' contains a 1D tensor of YYYYMMDD integers matching the time dimension.
                       'feature_names' contains a list of feature names.
                       'feature_groupings' contains a dictionary of feature groupings.
        """
        x, y, field_id = self._dataset[idx]

        feats, dates = x
        extras = {"field_id": field_id}
        extras["date"] = dates

        x_grouped = {
            key: torch.stack(
                [feats[features.index(feature_name)] for feature_name in features]
            )
            for key, features in FEATURE_GROUPINGS.items()
        }
        extras["feature_names"] = list(x_grouped.keys())
        extras["feature_groupings"] = FEATURE_GROUPINGS

        return x_grouped, y, extras

    @property
    def num_classes(self) -> int:
        """Return the number of classes in the dataset."""
        if self._num_classes is None:
            self._num_classes = len(self.CLASS_NAMES)
        return self._num_classes

    @property
    def sequence_length(self) -> int:
        """Return the sequence length of time series."""
        if self._sequence_length is None:
            x, _, _ = self._dataset[0]
            # Handle case where underlying dataset returns (feats, dates)
            if isinstance(x, tuple) and len(x) == 2:
                feats, _dates = x
            else:
                feats = x
            # Time is on the last axis: (..., T)
            self._sequence_length = feats.shape[-1]
        return self._sequence_length

    @property
    def num_features(self) -> int:
        """Return the number of features per time step."""
        if self._num_features is None:
            x, _, _ = self._dataset[0]
            # Handle case where underlying dataset returns (feats, dates)
            if isinstance(x, tuple) and len(x) == 2:
                feats, _dates = x
            else:
                feats = x
            # Features are on the first axis when time is last
            self._num_features = feats.shape[0]
        return self._num_features
