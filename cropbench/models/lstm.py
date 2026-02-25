"""
LSTM baseline for time-series crop data.

Input shape (B, T, F). Uses last hidden state (or mean over time) and a linear head
for classification or regression.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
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
        self.head = nn.Linear(d + static_size, num_classes if self._is_regression else num_classes)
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
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        x_static: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x: (B, T, F_temporal)
        lengths: optional (B,) int tensor of valid lengths (for masking padding).
        x_static: optional (B, S) static feature vector to concatenate after temporal encoding.
        """
        # Pack if lengths provided for correct last-step handling
        if lengths is not None:
            # lengths should be on CPU for pack_padded_sequence
            lengths_cpu = lengths.cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths_cpu, batch_first=True, enforce_sorted=False
            )
            out, (h_n, c_n) = self.lstm(packed)
            # h_n: (num_layers * num_dirs, B, hidden_size)
            if self.lstm.bidirectional:
                h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (B, hidden_size*2)
            else:
                h_last = h_n[-1]  # (B, hidden_size)
        else:
            out, (h_n, c_n) = self.lstm(x)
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
