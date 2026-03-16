"""
LSTM baseline for time-series crop data.

Input shape (B, T, F). Uses last hidden state (or mean over time) and a linear head
for classification or regression.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, Any, List
from loguru import logger


class LSTMBaseline(nn.Module):
    """
    LSTM baseline: input (B, T, F), optional masking, output (B, num_classes) or (B, 1).

    Use last hidden state (or mean over non-masked steps) and a linear head.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_classes: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = False,
        pool: str = "last",  # "last" or "mean"
        static_size: int = 0,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self._is_regression = num_classes == 1
        self.pool = pool
        self.static_size = static_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        d = hidden_size * 2 if bidirectional else hidden_size
        self.head = nn.Linear(
            d + static_size, num_classes if self._is_regression else num_classes
        )
        logger.debug(
            "Initialized LSTMBaseline(input_size={}, hidden_size={}, num_layers={}, "
            "bidirectional={}, pool={}, static_size={}, num_classes={})",
            input_size,
            hidden_size,
            num_layers,
            bidirectional,
            pool,
            static_size,
            num_classes,
        )

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        extras: Dict[str, Any],
        modality_roles: Dict[str, List[str]],
    ) -> torch.Tensor:
        """
        x_dict: Dict[str, torch.Tensor]
        extras: Dict[str, Any]
        modality_roles: Dict[str, List[str]]
        """
        x_temporal = []
        x_static = []
        for key, value in x_dict.items():
            if key in modality_roles["temporal"]:
                x_temporal.append(value)
            elif key in modality_roles["static"]:
                x_static.append(value)

        x_temporal = torch.cat(x_temporal, dim=2)  # (B, T, F)
        x_static = torch.cat(x_static, dim=1) if x_static else None  # (B, S)

        out, (h_n, c_n) = self.lstm(x_temporal)
        if self.pool == "last":
            if self.lstm.bidirectional:
                h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)
            else:
                h_last = h_n[-1]
        else:
            # mean over time
            out = out  # (B, T, hidden_size * num_dirs)
            h_last = out.mean(dim=1)

        # Optionally concatenate static features (B, S) after temporal encoding
        if x_static is not None:
            if self.static_size > 0 and x_static.size(-1) != self.static_size:
                raise ValueError(
                    f"x_static last dim={x_static.size(-1)} does not match static_size={self.static_size}"
                )
            h_last = torch.cat([h_last, x_static], dim=-1)

        logits = self.head(h_last)
        if self._is_regression:
            return logits.squeeze(-1)  # (B,)
        return logits  # (B, num_classes)
