"""
BreizhCrop Dataset Wrapper

This module wraps the existing BreizhCrop dataset class to make it compatible
with the CropBench framework.
"""

from typing import Optional
from torch.utils.data import ConcatDataset
from .base import BaseCropDataset

try:
    import breizhcrops as bzh
    BREIZHCROPS_AVAILABLE = True
except ImportError:
    BREIZHCROPS_AVAILABLE = False
    bzh = None


class BreizhCropDataset(BaseCropDataset):
    """
    BreizhCrop dataset that combines multiple regions.
    
    This class combines multiple regions and provides train/val/test splits
    following the BreizhCrop convention:
    - Train: frh01 + frh02
    - Val: frh03
    - Test: frh04
    
    Returns:
        __getitem__ returns (x_tensor, y_label, extras_dict) where:
        - x_tensor: Time series tensor of shape (sequence_length=45, num_features=13) with S2_L2A data
        - y_label: Crop type label as integer tensor (0-12, 13 classes)
        - extras_dict: Dictionary with 'field_id' key
    
    Args:
        level: Processing level (default: 'L2A')
        root: Root directory for data (optional, passed to breizhcrops)
        preload_ram: Whether to preload data into RAM (optional)
        **kwargs: Additional arguments passed to breizhcrops.BreizhCrops
    """
    
    # Crop class names (13 classes)
    CLASS_NAMES = [
        'barley',
        'wheat', 
        'rapeseed',
        'corn',
        'fodder',
        'fallow',
        'misc.',
        'orchards',
        'cereals',
        'perm. meadow',
        'sprotein crops',
        'temp. meadows',
        'vegetables'
    ]
    
    def __init__(
        self,
        level: str = 'L2A',
        split: str = 'train',
        root: Optional[str] = None,
        preload_ram: bool = False,
        **kwargs
    ):
        if not BREIZHCROPS_AVAILABLE:
            raise ImportError(
                "breizhcrops package is not installed. "
                "Please install it with: pip install breizhcrops"
            )
        
        # Initialize individual region datasets
        init_kwargs = {'level': level, **kwargs}
        if root is not None:
            init_kwargs['root'] = root
        if preload_ram:
            init_kwargs['preload_ram'] = preload_ram
        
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
            raise ValueError(f"Unknown split: {split}. Must be 'train', 'val', or 'test'")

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
            Tuple of (time_series, label, extras) where extras contains 'field_id'
        """
        x, y, field_id = self._dataset[idx]
        
        # Wrap field_id in extras dict
        extras = {'field_id': field_id}
        return x, y, extras
    
    @property
    def num_classes(self) -> int:
        """Return the number of classes in the dataset."""
        if self._num_classes is None:
            # Get a sample to determine number of classes
            unique_labels = set()
            sample_size = min(1000, len(self._dataset))
            for i in range(sample_size):
                _, y, _ = self._dataset[i]
                unique_labels.add(y.item())
            self._num_classes = len(unique_labels)
        return self._num_classes
    
    @property
    def sequence_length(self) -> int:
        """Return the sequence length of time series."""
        if self._sequence_length is None:
            x, _, _ = self._dataset[0]
            self._sequence_length = x.shape[0]
        return self._sequence_length
    
    @property
    def num_features(self) -> int:
        """Return the number of features per time step."""
        if self._num_features is None:
            x, _, _ = self._dataset[0]
            self._num_features = x.shape[1]
        return self._num_features
