"""Tests for Lightning-based training utilities (no real data files required)."""

import torch
import pytest

from cropbench.training import TimeSeriesLightningModule, build_backbone


class _ToyDataset(torch.utils.data.Dataset):
    """Tiny synthetic (T, F) regression dataset for smoke-testing training loop."""

    def __init__(self, n=32, T=5, F=3):
        self._X = torch.randn(n, T, F)
        self._y = torch.randn(n)
        self._num_features = F

    def __len__(self):
        return len(self._X)

    def __getitem__(self, idx):
        x = self._X[idx]
        y = self._y[idx]
        extras = {}
        return x, y, extras

    @property
    def num_features(self):
        return self._num_features

    @property
    def num_classes(self):
        return 1


def _collate(batch):
    xs = [b[0] for b in batch]
    ys = [b[1] for b in batch]
    x = torch.stack(xs, dim=0)
    y = torch.stack(ys, dim=0)
    lengths = None
    return x, y, lengths


@pytest.mark.skipif(
    pytest.importorskip("pytorch_lightning", reason="pytorch-lightning not installed")
    is None,
    reason="pytorch-lightning not installed",
)
def test_timeseries_lightning_module_lstm_fast_dev_run():
    import pytorch_lightning as pl

    ds = _ToyDataset(n=16, T=7, F=4)
    loader = torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=_collate)

    backbone = build_backbone(
        model_name="lstm", input_size=ds.num_features, num_classes=1
    )
    module = TimeSeriesLightningModule(
        backbone=backbone,
        task="regression",
        num_classes=1,
        lr=1e-3,
        weight_decay=0.0,
    )

    trainer = pl.Trainer(
        max_epochs=1,
        fast_dev_run=True,
        accelerator="cpu",
    )
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)
