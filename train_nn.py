from __future__ import annotations

from sys import stdout

import pytorch_lightning as pl
import torch
from loguru import logger
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from cropbench.training.lightning_utils import (
    TimeSeriesDataModule,
    SequenceLightningModule,
)


@hydra.main(config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # remove any existing log handlers
    logger.remove()
    logger.add(stdout, level=str(cfg.log_level))

    logger.debug("Starting neural network training entrypoint.")
    logger.debug("Full config:\n{}", OmegaConf.to_yaml(cfg))

    # Data
    dm = TimeSeriesDataModule(cfg)
    dm.setup()

    # Model backbone (LSTM / Transformer) from existing configs
    backbone = instantiate(
        cfg.model,
        input_size=9, # TODO: fix this
        num_classes=dm.num_classes,
    )

    # Lightning module wrapper
    task_type = str(cfg.task_type).lower()
    if task_type not in ("regression", "classification"):
        raise ValueError(f"Unsupported task_type: {task_type}")

    lr = float(getattr(cfg, "lr", 1e-3))
    weight_decay = float(getattr(cfg, "weight_decay", 0.0))

    model = SequenceLightningModule(
        backbone=backbone,
        task_type=task_type,
        lr=lr,
        weight_decay=weight_decay,
    )

    # Trainer
    trainer = pl.Trainer(
        max_epochs=getattr(cfg, "max_epochs", 50),
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        log_every_n_steps=50,
    )

    # Fit + test
    trainer.fit(model, datamodule=dm)
    trainer.test(model, datamodule=dm)


if __name__ == "__main__":
    main()

