from typing import Dict, Tuple, Any

import torch
from torch.utils.data import Dataset


class SpatialFlatteningDataset(Dataset):
    """
    Generic spatial flattening wrapper.

    This wraps a dataset whose __getitem__ returns a tuple:

        (x, y, extras)

    where:
        - x is a dict mapping modality names to tensors of shape (C, H, W, T)
          (e.g. S1/S2/Planet cubes, time-last).
        - y is a spatial label map of shape (H, W) or compatible.
        - extras is an arbitrary metadata dict.

    The wrapper **redefines the index space** so that:

        base[idx]      -> one spatial patch (all H×W pixels)
        flatten[k]     -> a single pixel within some base[idx]

    Each __getitem__ of this wrapper returns:
        x_pixel_dict: dict[key -> Tensor of shape (C, T)]
        y_pixel:      scalar label for that pixel
        extras_pixel: extras dict augmented with:
                      - 'sample_index': index in the base dataset
                      - 'row', 'col':  pixel coordinates within the patch
    """

    def __init__(self, base_dataset: Dataset):
        self.base_dataset = base_dataset

        # Inspect first sample to infer spatial dimensions
        x0, y0, _ = self.base_dataset[0]
        if not isinstance(x0, dict):
            raise TypeError(
                "SpatialFlatteningDataset expects base_dataset[idx] to return "
                "(x_dict, y, extras) with x_dict a dict."
            )

        first_tensor = next(iter(x0.values()))
        if first_tensor.ndim != 4:
            raise ValueError(
                "Expected tensors in x_dict to have shape (C, H, W, T). "
                f"Got tensor with shape {tuple(first_tensor.shape)}."
            )

        _, H, W, _ = first_tensor.shape
        self._height = int(H)
        self._width = int(W)
        self._pixels_per_sample = self._height * self._width

    def __len__(self) -> int:
        return len(self.base_dataset) * self._pixels_per_sample


    @property
    def num_classes(self) -> int:
        """
        Forward num_classes from the base dataset when available.
        Spatial flattening does not change the label space.
        """
        return self.base_dataset.num_classes

    @property
    def num_features(self) -> int:
        """
        Forward num_features from the base dataset when available.
        Spatial flattening does not change the feature dimension per time step.
        """
        return self.base_dataset.num_features

    @property
    def sequence_length(self) -> int:
        """
        Forward sequence_length from the base dataset when available.
        Spatial flattening does not change the temporal axis.
        """
        return self.base_dataset.sequence_length

    def _unravel_index(self, flat_idx: int) -> Tuple[int, int, int]:
        """
        Map a flattened pixel index to (sample_index, row, col).
        """
        sample_index = flat_idx // self._pixels_per_sample
        pixel_index = flat_idx % self._pixels_per_sample
        row = pixel_index // self._width
        col = pixel_index % self._width
        return int(sample_index), int(row), int(col)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Any, Dict[str, Any]]:
        sample_index, row, col = self._unravel_index(idx)

        x_dict, y_map, extras = self.base_dataset[sample_index]

        # Extract per-pixel time series for each modality:
        # (C, H, W, T) -> (C, T) by selecting [ :, row, col, : ]
        x_pixel: Dict[str, torch.Tensor] = {}
        for key, tensor in x_dict.items():
            if tensor.ndim != 4:
                raise ValueError(
                    "SpatialFlatteningDataset expects tensors in x_dict "
                    f"to have shape (C, H, W, T). Got shape {tuple(tensor.shape)} for key '{key}'."
                )
            x_pixel[key] = tensor[:, row, col, :]

        # Label for this pixel (assumes y_map is at least 2D spatial)
        y_pixel = y_map[row, col]

        extras_pixel: Dict[str, Any] = dict(extras)
        extras_pixel.update(
            {
                "sample_index": int(sample_index),
                "row": int(row),
                "col": int(col),
            }
        )

        return x_pixel, y_pixel, extras_pixel

