from __future__ import annotations

import json

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from cropbench.training.lightning_utils import (
    TimeSeriesDataModule,
    FMLightningModule,
)
from pytorch_lightning.callbacks import RichProgressBar


torch.set_float32_matmul_precision('high')

def train_fm(cfg: DictConfig) -> None:
    """
    Train a foundation-model style backbone.
    """
    pl.seed_everything(cfg.seed, workers=True)

    # # Data
    dm = TimeSeriesDataModule(cfg)
    dm.setup()

    # # Model backbone (e.g. CropFMBackbonePooled) from config
    backbone = instantiate(cfg.model, num_classes=dm.num_classes)

    if cfg.model.pretrained_ckpt_path:
        backbone.load_from_checkpoint(cfg.model.pretrained_ckpt_path)

    backbone.debug_backbone(
        cfg.model.pretrained_ckpt_path
    )  # debug the backbone ckpt loading. print shows up if logger is set to debug.

    # Lightning module wrapper
    task_type = str(cfg.task_type).lower()
    if task_type not in ("regression", "classification"):
        raise ValueError(f"Unsupported task_type: {task_type}")


    model = FMLightningModule(
        backbone=backbone,
        task_type=task_type,
        lr=cfg.trainer.lr,
        weight_decay=cfg.trainer.weight_decay,
        cfg=cfg,
    )

    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        callbacks=[RichProgressBar(
            leave=True,
        )],
    )

    # Fit + test
    trainer.fit(model, datamodule=dm)
    test_results = trainer.test(model, datamodule=dm)

    # test_results is a list of dicts (one per dataloader); take the first.
    if test_results:
        flat_metrics = {
            k: float(v) if not isinstance(v, torch.Tensor) else float(v.item())
            for k, v in test_results[0].items()
        }
        metrics_payload = {
            "seed": int(cfg.seed),
            "dataset_target": str(cfg.dataset._target_),
            "model_target": str(cfg.model._target_),
            "pretrained_ckpt_path": str(cfg.model.pretrained_ckpt_path),
            "task_type": str(cfg.task_type),
            "trainer": "lightning_fm",
            "metrics": flat_metrics,
        }
        with open("metrics.json", "w") as f:
            json.dump(metrics_payload, f, indent=2)
