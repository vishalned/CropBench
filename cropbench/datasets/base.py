"""
Base dataset interface for CropBench

All dataset implementations should follow this interface to ensure compatibility
with the benchmarking framework.
"""

from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional
import torch


class BaseCropDataset(ABC):
    """
    Abstract base class for crop classification datasets.
    
    All datasets should inherit from this class and implement the required methods.
    The dataset should return tuples of (x, y, extras) where:
    - x: Input data (can be tensor, dict, or other format)
    - y: Label (can be tensor scalar, tensor map, or other format)
    - extras: Dictionary with additional metadata (e.g., field_id, location_id, dates, etc.)
              Can be empty dict if no extras are available
    """
    
    @abstractmethod
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        pass
    
    @abstractmethod
    def __getitem__(self, idx: int) -> Tuple[Any, Any, Dict[str, Any]]:
        """
        Get a single sample from the dataset.
        
        Returns:
            Tuple of (x, y, extras) where:
            - x: Input data (format depends on dataset)
            - y: Label (format depends on dataset)
            - extras: Dictionary with additional metadata (e.g., field_id, location_id, etc.)
                      Can be empty dict {} if no extras available
        """
        pass
    
    @property
    @abstractmethod
    def num_classes(self) -> int:
        """Return the number of classes in the dataset."""
        pass
    
    @property
    @abstractmethod
    def sequence_length(self) -> int:
        """Return the sequence length of time series."""
        pass
    
    @property
    @abstractmethod
    def num_features(self) -> int:
        """Return the number of features per time step."""
        pass
