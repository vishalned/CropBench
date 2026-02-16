"""
PyTorch Lightning modules for time-series baselines in CropBench.

These wrap the LSTM / Transformer baselines and provide a generic training loop
for regression (e.g. yield / phenology DOY) and classification (e.g. crop type).
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import torch
from torch import nn

import pytorch_lightning as pl

from cropbench.models import LSTMBaseline, TransformerBaseline


TaskType = Literal["regression", "classification"]


class TimeSeriesLightningModule(pl.LightningModule):
    """
    Generic Lightning module for time-series tasks using LSTM / Transformer.

    - Expects input batches as:
        x: (B, T, F)
        y: (B,) for regression or long labels for classification
        lengths: optional (B,) valid lengths (for padded sequences like YieldMapping)
    - Uses MSE loss for regression, CrossEntropy for classification.
    """

    def __init__(
        self,
        backbone: nn.Module,
        task: TaskType = "regression",
        num_classes: int = 1,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["backbone"])
        self.backbone = backbone
        self.task = task
        self.num_classes = num_classes
        self.lr = lr
        self.weight_decay = weight_decay

        if task == "regression":
            self.criterion = nn.MSELoss()
        else:
            self.criterion = nn.CrossEntropyLoss()

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Delegate to backbone (LSTM / Transformer) which already supports lengths
        if lengths is not None:
            return self.backbone(x, lengths=lengths)
        return self.backbone(x)

    def _step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        stage: str,
    ) -> torch.Tensor:
        x, y, lengths = batch
        logits = self.forward(x, lengths=lengths)

        if self.task == "regression":
            # y: (B,), logits: (B,)
            loss = self.criterion(logits, y)
            self.log(f"{stage}_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        else:
            # y: (B,), logits: (B, num_classes)
            loss = self.criterion(logits, y.long())
            self.log(f"{stage}_loss", loss, prog_bar=True, on_step=False, on_epoch=True)

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                acc = (preds == y.long()).float().mean()
            self.log(f"{stage}_acc", acc, prog_bar=True, on_step=False, on_epoch=True)

        return loss

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        batch_idx: int,
    ) -> torch.Tensor:
        return self._step(batch, stage="train")

    def validation_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        batch_idx: int,
    ) -> torch.Tensor:
        return self._step(batch, stage="val")

    def test_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        batch_idx: int,
    ) -> torch.Tensor:
        return self._step(batch, stage="test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        return optimizer

