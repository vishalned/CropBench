from __future__ import annotations

from sys import stdout
import json

import pytorch_lightning as pl
import torch
from loguru import logger
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from cropbench.training.lightning_utils import (
    TimeSeriesDataModule,
    FMLightningModule,
)


@hydra.main(config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    pl.seed_everything(cfg.seed)
    # remove any existing log handlers
    logger.remove()
    logger.add(stdout, level=str(cfg.log_level))

    logger.debug("Starting foundation-model training entrypoint.")
    logger.debug("Full config:\n{}", OmegaConf.to_yaml(cfg))

    # # Data
    dm = TimeSeriesDataModule(cfg)
    dm.setup()

    # # Model backbone (e.g. CropFMBackbonePooled) from config
    backbone = instantiate(cfg.model, num_classes=dm.num_classes)

    if cfg.model.pretrained_ckpt_path:
        backbone.load_from_cropfm_checkpoint(cfg.model.pretrained_ckpt_path)

    backbone.debug_backbone(cfg.model.pretrained_ckpt_path) # debug the backbone ckpt loading. print shows up if logger is set to debug.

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
            "trainer": "lightning_fm",
            "metrics": flat_metrics,
        }
        with open("metrics.json", "w") as f:
            json.dump(metrics_payload, f, indent=2)


if __name__ == "__main__":
    main()

