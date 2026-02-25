"""
Naive Transformer baseline for time-series crop data.

Input shape (B, T, F). Linear projection to d_model, sinusoidal positional encoding,
transformer encoder, mean pooling (optionally with mask), linear head.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
from loguru import logger


def _sinusoidal_encoding(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    """(T, d_model) sinusoidal positional encoding."""
    pe = torch.zeros(seq_len, d_model, device=device)
    position = torch.arange(0, seq_len, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class TransformerBaseline(nn.Module):
    """
    Naive transformer encoder baseline: (B, T, F) -> (B, num_classes) or (B, 1).

    - Linear projection F -> d_model
    - Sinusoidal positional encoding
    - Transformer encoder (no decoder)
    - Mean over time (optionally masked by lengths)
    - Linear head to num_classes or 1
    """

    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        num_classes: int = 1,
        static_size: int = 0,
    ):
        super().__init__()
        self.input_size = input_size
        self.d_model = d_model
        self.num_classes = num_classes
        self._is_regression = num_classes == 1
        self.static_size = static_size

        self.input_proj = nn.Linear(input_size, d_model)
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.head = nn.Linear(d_model + static_size, num_classes if self._is_regression else num_classes)

        self._pe: Optional[torch.Tensor] = None
        logger.debug(
            "Initialized TransformerBaseline(input_size={}, d_model={}, nhead={}, "
            "num_encoder_layers={}, dim_feedforward={}, dropout={}, static_size={}, num_classes={})",
            input_size,
            d_model,
            nhead,
            num_encoder_layers,
            dim_feedforward,
            dropout,
            static_size,
            num_classes,
        )

    def _get_pe(self, T: int, device: torch.device) -> torch.Tensor:
        if self._pe is None or self._pe.size(0) < T:
            self._pe = _sinusoidal_encoding(max(T, 512), self.d_model, device)
        return self._pe[:T]

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        x_static: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x: (B, T, F_temporal)
        lengths: optional (B,) int, number of valid steps per sample (for masking).
        x_static: optional (B, S) static feature vector concatenated after encoder pooling.
        """
        B, T, F = x.shape
        device = x.device
        x = self.input_proj(x)  # (B, T, d_model)
        x = x + self._get_pe(T, device).to(x.dtype)
        x = self.dropout(x)

        # Create key_padding_mask for transformer: True = ignore
        if lengths is not None:
            # key_padding_mask: (B, T), True where to ignore
            key_padding_mask = torch.arange(T, device=device)[None, :] >= lengths[:, None]
        else:
            key_padding_mask = None

        x = self.transformer(x, src_key_padding_mask=key_padding_mask)  # (B, T, d_model)

        # Mean pooling (only over valid steps if lengths given)
        if lengths is not None and lengths.min() > 0:
            mask = (torch.arange(T, device=device)[None, :] < lengths[:, None]).to(x.dtype)
            x = (x * mask.unsqueeze(-1)).sum(dim=1) / (lengths.unsqueeze(-1).to(x.dtype) + 1e-8)
        else:
            x = x.mean(dim=1)  # (B, d_model)

        # Optionally concatenate static features (B, S) after temporal encoding
        if x_static is not None:
            if self.static_size > 0 and x_static.size(-1) != self.static_size:
                raise ValueError(
                    f"x_static last dim={x_static.size(-1)} does not match static_size={self.static_size}"
                )
            x = torch.cat([x, x_static], dim=-1)

        logits = self.head(x)
        if self._is_regression:
            return logits.squeeze(-1)  # (B,)
        return logits  # (B, num_classes)
