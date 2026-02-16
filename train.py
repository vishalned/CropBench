"""
Entry point for training CropBench baselines with PyTorch Lightning + Hydra.

Supports:
- Datasets:
    - BreizhCropDataset (classification)
    - PhenologyTimeSeriesDataset (regression)
    - YieldMappingDataset (regression, with optional seq_length masking)
    - CYBenchYieldDataset (regression, via simple (T, F) stacking of time series)
- Models:
    - LSTM baseline
    - Transformer baseline

Usage (from repo root, after installing deps):

    python train.py model=lstm dataset=phenology
    python train.py model=transformer dataset=yieldmapping
    python train.py model=lstm dataset=breizhcrop model.task=classification

This script is intentionally generic and uses only paths / options from Hydra
configs under `configs/`.
"""

from __future__ import annotations

from typing import Any

from loguru import logger
import pytorch_lightning as pl

import hydra
from omegaconf import DictConfig, OmegaConf

from cropbench.training import (
    build_datasets,
    build_dataloaders,
    build_module,
)


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    # Configure loguru level from Hydra config (log_level: INFO / DEBUG / ...).
    from sys import stdout
    logger.remove()
    logger.add(stdout, level=str(cfg.log_level))

    logger.debug("Starting CropBench training entrypoint.")
    logger.debug("Full config:\n{}", OmegaConf.to_yaml(cfg))

    pl.seed_everything(int(cfg.seed), workers=True)
    logger.debug("Set random seed to {}", int(cfg.seed))

    logger.debug("Building datasets (name='{}')", cfg.dataset.name)
    train_ds, val_ds, test_ds, normalizer, seq_length_key = build_datasets(cfg)
    logger.debug(
        "Datasets built: train={} samples, val={}, test={}",
        len(train_ds),
        len(val_ds),
        len(test_ds),
    )

    logger.debug("Building dataloaders (batch_size={}, num_workers={})", cfg.batch_size, cfg.num_workers)
    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds, cfg, seq_length_key
    )

    # Use a small sample to infer num_features / num_classes etc.
    example_ds = train_ds
    logger.debug("Building model module (model='{}')", cfg.model.name)
    module = build_module(cfg, example_ds)
    logger.debug("Model module constructed.")

    trainer_cfg = cfg.trainer
    trainer = pl.Trainer(
        max_epochs=trainer_cfg.max_epochs,
        accelerator=trainer_cfg.accelerator,
        devices=trainer_cfg.devices,
        precision=trainer_cfg.precision,
        log_every_n_steps=10,
    )

    logger.debug("Starting training loop.")
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    logger.debug("Training finished. Starting test evaluation.")
    trainer.test(module, dataloaders=test_loader)
    logger.debug("Test evaluation finished.")


if __name__ == "__main__":
    main()

