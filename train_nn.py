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
from cropbench.datasets import CYBenchYieldDataset
from cropbench.datasets.cybench import (
    TIME_SERIES_PREDICTORS,
    SOIL_PROPERTIES,
    LOCATION_PROPERTIES,
)
import json

from pytorch_lightning.callbacks import RichModelSummary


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

    # Decide input_size / static_size for the sequence backbone.
    # For CYBench (dict-style x with temporal + static predictors), use:
    # - input_size = number of temporal predictors
    # - static_size = number of static predictors
    # For other datasets, fall back to dm.num_features and static_size=0.
    base_ds = dm.train_ds
    while hasattr(base_ds, "_dataset"):
        base_ds = base_ds._dataset

    if isinstance(base_ds, CYBenchYieldDataset):
        input_size = len(TIME_SERIES_PREDICTORS)
        static_size = len(SOIL_PROPERTIES) + len(LOCATION_PROPERTIES)
    else:
        input_size = dm.num_features
        static_size = 0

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
    )

    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        callbacks=[RichModelSummary(max_depth=2)],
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
            "dataset_target": str(cfg.dataset._target_),
            "model_target": str(cfg.model._target_),
            "task_type": str(cfg.task_type),
            "trainer": "lightning",
            "metrics": flat_metrics,
        }
        with open("metrics.json", "w") as f:
            json.dump(metrics_payload, f, indent=2)


if __name__ == "__main__":
    main()

