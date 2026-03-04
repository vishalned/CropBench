"""
Training utilities for CropBench (Lightning-based modules and builders).
"""

from .trainer_naive import train_naive
from .trainer_nn import train_nn

__all__ = [
    "train_naive",
    "train_nn",
]