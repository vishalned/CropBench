"""
Naive Transformer baseline for time-series crop data.

Input shape (B, T, F). Linear projection to d_model, sinusoidal positional encoding,
transformer encoder, mean pooling (optionally with mask), linear head.
"""

from __future__ import annotations

import math
from typing import Optional, Dict, Any, List

import torch
import torch.nn as nn
from loguru import logger


def _sinusoidal_encoding(
    seq_len: int, d_model: int, device: torch.device
) -> torch.Tensor:
    """(T, d_model) sinusoidal positional encoding."""
    pe = torch.zeros(seq_len, d_model, device=device)
    position = torch.arange(0, seq_len, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32, device=device)
        * (-math.log(10000.0) / d_model)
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
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )
        self.head = nn.Linear(
            d_model + static_size, num_classes if self._is_regression else num_classes
        )

        self._pe: Optional[torch.Tensor] = None
        logger.debug(
            "Initialized TransformerBaseline(input_size={}, d_model={}, nhead={}, "
            "num_encoder_layers={}, dim_feedforward={}, dropout={}, num_classes={}, static_size={})",
            input_size,
            d_model,
            nhead,
            num_encoder_layers,
            dim_feedforward,
            dropout,
            num_classes,
            static_size,
        )

    def _get_pe(self, T: int, device: torch.device) -> torch.Tensor:
        if self._pe is None or self._pe.size(0) < T:
            self._pe = _sinusoidal_encoding(max(T, 512), self.d_model, device)
        return self._pe[:T]

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        extras: Dict[str, Any],
        modality_roles: Dict[str, List[str]],
    ) -> torch.Tensor:
        """
        x_dict: Dict[str, torch.Tensor]
        extras: Dict[str, Any]
        """
        # now we apply model specific concatenation of features.
        # for this naive transformer, we concatenate temporal features to one tensor
        # and static features to another tensor

        x_temporal = []
        x_static = []
        for key, value in x_dict.items():
            if key in modality_roles["temporal"]:
                x_temporal.append(value)
            elif key in modality_roles["static"]:
                x_static.append(value)

        x_temporal = torch.cat(x_temporal, dim=2)  # (B, T, F)
        x_static = torch.cat(x_static, dim=1) if x_static else None  # (B, S)

        B, T, F = x_temporal.shape
        device = x_temporal.device

        x_temporal = self.input_proj(x_temporal)  # (B, T, d_model)
        x_temporal = x_temporal + self._get_pe(T, device).to(x_temporal.dtype)
        x_temporal = self.dropout(x_temporal)

        x_temporal = self.transformer(x_temporal)  # (B, T, d_model)

        # mean pooling
        x_temporal = x_temporal.mean(dim=1)  # (B, d_model)

        # Optionally concatenate static features (B, S) after temporal encoding
        if x_static is not None:
            x_temporal = torch.cat([x_temporal, x_static], dim=-1)

        logits = self.head(x_temporal)
        if self._is_regression:
            return logits.squeeze(-1)  # (B,)
        return logits  # (B, num_classes)
