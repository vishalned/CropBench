"""
Dataset wrapper that selects a subset of features.
"""

from typing import Any, Dict, List, Union, Optional
import numpy as np
import torch
from torch.utils.data import Dataset
from loguru import logger

class FeatureSelectionDataset(Dataset):
    """
    Wraps a dataset that returns (x, y, extras) and selects a subset of features.
    
    Args:
        dataset: The dataset to wrap.
        features_to_keep: A dictionary mapping modality names (e.g. 'sentinel2')
            to either a list of band names to keep (e.g. ['B2', 'B3']) or 'all'.
            If a modality from the dataset is not in this dictionary, it will be kept by default.
            If you want to explicitly drop a modality, set its value to an empty list [].
    """
    def __init__(
        self,
        dataset: Dataset,
        features_to_keep: Dict[str, Union[str, List[str]]],
    ):
        self._dataset = dataset
        self.features_to_keep = features_to_keep

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int):
        x, y, extras = self._dataset[idx]
        
        if not isinstance(x, dict):
            return x, y, extras
        
        orig_groupings = extras.get("feature_groupings", {})
        new_x = {}
        new_groupings = {}
        kept_indices = {}

        for k, v in x.items():
            # If not specified, default to keeping all for backwards compatibility
            keep = self.features_to_keep.get(k, "all")
            
            if keep == "all":
                new_x[k] = v
                if k in orig_groupings:
                    new_groupings[k] = orig_groupings[k]
                kept_indices[k] = "all"
                continue
            
            # keep is a list of bands
            orig_bands = orig_groupings.get(k, [])
            if not orig_bands:
                # If no band names available, assume we can't subset safely
                new_x[k] = v
                new_groupings[k] = []
                kept_indices[k] = "all"
                continue
            
            indices = [orig_bands.index(b) for b in keep if b in orig_bands]
            
            if len(indices) == 0:
                continue # drop the modality completely
            
            # identify feature axis
            # generally we assume the axis matching len(orig_bands) is the feature axis
            axes_matching = [i for i, dim in enumerate(v.shape) if dim == len(orig_bands)]
            if not axes_matching:
                new_x[k] = v
                new_groupings[k] = orig_bands
                kept_indices[k] = "all"
                continue
            
            feature_axis = axes_matching[0]
            if isinstance(v, torch.Tensor):
                new_x[k] = torch.index_select(v, feature_axis, torch.tensor(indices, device=v.device))
            else:
                new_x[k] = np.take(v, indices, axis=feature_axis)
                
            new_groupings[k] = [orig_bands[i] for i in indices]
            kept_indices[k] = indices

        new_extras = extras.copy()
        new_extras["feature_groupings"] = new_groupings
        new_extras["feature_names"] = list(new_x.keys())
        # Store kept indices so downstream normalization can subset old stats
        # this is important if we need a subset of the bands (and not only a subset of features)
        new_extras["_kept_indices"] = kept_indices

        return new_x, y, new_extras

    @property
    def num_classes(self) -> int:
        return getattr(self._dataset, "num_classes", 1)

    @property
    def sequence_length(self) -> int:
        return getattr(self._dataset, "sequence_length", 0)

    @property
    def num_features(self) -> int:
        # Note: this might be inaccurate after selection depending on how the
        # underlying dataset computed it, but it handles basic cases.
        return getattr(self._dataset, "num_features", 0)
