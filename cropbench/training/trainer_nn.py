from __future__ import annotations


import pytorch_lightning as pl
import torch
from loguru import logger
from hydra.utils import instantiate
from omegaconf import DictConfig

from cropbench.training.lightning_utils import (
    TimeSeriesDataModule,
    SequenceLightningModule,
)
import json
from typing import Dict, List
from pytorch_lightning.callbacks import RichModelSummary, RichProgressBar


def _infer_input_size(
    sample: Dict[str, torch.Tensor], modality_roles: Dict[str, List[str]]
) -> int:
    """
    Infer the input size for the model based on the sample and modality roles.

    This is before the training module, hence the shape is (F, T) or (F)
    """
    x, y, extras = sample
    temporal_features = []
    static_features = []
    for key, value in x.items():
        if key in modality_roles["temporal"]:
            temporal_features.append(value.shape[0])
        elif key in modality_roles["static"]:
            static_features.append(value.shape[0])
    return sum(temporal_features), sum(static_features)


def train_nn(cfg: DictConfig) -> None:
    """
    Train a neural network model.
    """

    pl.seed_everything(cfg.seed, workers=True)
    # Data
    dm = TimeSeriesDataModule(cfg)
    dm.setup()
    input_size, static_size = _infer_input_size(dm.train_ds[0], dm.modality_roles)

    logger.info(f"Number of input temporal features: {input_size}")
    logger.info(f"Number of input static features: {static_size}")

    # Model backbone (LSTM / Transformer) from existing configs
    backbone = instantiate(
        cfg.model,
        input_size=input_size,
        static_size=static_size,
        num_classes=dm.num_classes,
    )

    # Lightning module wrapper
    task_type = str(cfg.task_type).lower()
    if task_type not in ("regression", "classification"):
        raise ValueError(f"Unsupported task_type: {task_type}")

    model = SequenceLightningModule(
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
        callbacks=[RichModelSummary(max_depth=2), RichProgressBar(
            leave=True,
        )],
        gradient_clip_val=cfg.trainer.get("gradient_clip_val", None),
        deterministic=cfg.trainer.deterministic
    )

    # Fit + test
    trainer.fit(model, datamodule=dm, ckpt_path=cfg.trainer.get("resume_ckpt_path"))
    val_results_list = trainer.validate(model, datamodule=dm) if cfg.get("eval_on_val", True) else []
    test_results_list = trainer.test(model, datamodule=dm)

    combined_results = {}
    if test_results_list:
        combined_results.update(test_results_list[0])
    if val_results_list:
        combined_results.update(val_results_list[0])
    test_results = [combined_results] if combined_results else []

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
            "task_type": str(cfg.task_type),
            "trainer": "lightning_nn",
            "num_train_samples": len(dm.train_ds),
            "metrics": flat_metrics,
        }
        with open("metrics.json", "w") as f:
            json.dump(metrics_payload, f, indent=2)

    # Save raw predictions for walk-forward global metric aggregation.
    if model._test_preds:
        preds = torch.cat(model._test_preds).tolist()
        targets = torch.cat(model._test_targets).tolist()
        with open("predictions.json", "w") as f:
            json.dump({"preds": preds, "targets": targets}, f)
