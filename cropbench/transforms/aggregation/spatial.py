from typing import Dict, Tuple, Any

import torch
from torch.utils.data import Dataset


class SpatialFlatteningDataset(Dataset):
    """
    Wrap a spatial dataset so that each index corresponds to a single pixel.

    Assumes base_dataset[idx] returns:
        x_dict: dict[str, Tensor] with shape (C, H, W, T) per modality
        y_map: Tensor with shape (H, W) (or broadcastable to that)
        extras: arbitrary dict

    This wrapper redefines the index space so that:
        base[i]   -> one patch (all H x W pixels)
        flat[j]   -> a single pixel within some base[i]

    Each __getitem__ returns:
        x_pixel_dict: dict[key -> Tensor of shape (C, T)]
        y_pixel:      scalar label for that pixel
        extras_pixel: extras dict plus:
                      - 'sample_index'
                      - 'row'
                      - 'col'
    """

    def __init__(self, base_dataset: Dataset):
        self.base_dataset = base_dataset

        # Infer spatial dimensions from first sample
        x0, y0, _ = self.base_dataset[0]
        first_tensor = next(iter(x0.values()))
        _, H, W, _ = first_tensor.shape

        self._height = int(H)
        self._width = int(W)
        self._pixels_per_sample = self._height * self._width

    def __len__(self) -> int:
        return len(self.base_dataset) * self._pixels_per_sample

    @property
    def num_classes(self) -> int:
        return self.base_dataset.num_classes

    @property
    def num_features(self) -> int:
        return self.base_dataset.num_features

    @property
    def sequence_length(self) -> int:
        return self.base_dataset.sequence_length

    def _unravel_index(self, flat_idx: int) -> Tuple[int, int, int]:
        sample_index = flat_idx // self._pixels_per_sample
        pixel_index = flat_idx % self._pixels_per_sample
        row = pixel_index // self._width
        col = pixel_index % self._width
        return int(sample_index), int(row), int(col)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Any, Dict[str, Any]]:
        sample_index, row, col = self._unravel_index(idx)

        x_dict, y_map, extras = self.base_dataset[sample_index]

        # Extract per-pixel time series: (C, H, W, T) -> (C, T)
        x_pixel: Dict[str, torch.Tensor] = {
            key: tensor[:, row, col, :]
            for key, tensor in x_dict.items()
        }

        # Label for this pixel
        y_pixel = y_map[row, col]

        # Per-pixel extras: copy base extras and add indices
        extras_pixel: Dict[str, Any] = dict(extras)
        extras_pixel["sample_index"] = int(sample_index)
        extras_pixel["row"] = int(row)
        extras_pixel["col"] = int(col)

        return x_pixel, y_pixel, extras_pixel