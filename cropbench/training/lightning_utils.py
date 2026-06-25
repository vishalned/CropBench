from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, List
from loguru import logger

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score

from cropbench.training.utils import apply_preprocessing

from cropbench.datasets import CYBenchYieldDataset
from cropbench.models import CropFMBackbonePooled





def _prep_regression_preds_targets(
    logits: torch.Tensor, y: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flatten (B, 1) predictions/targets to (B,) for metric updates."""
    pred = logits.detach().float()
    tgt = y.detach().float()
    if pred.dim() > 1 and pred.size(-1) == 1:
        pred = pred.squeeze(-1)
    if tgt.dim() > 1:
        tgt = tgt.squeeze(-1)
    return pred, tgt


def _get_metrics_from_cfg(cfg: DictConfig, num_classes: int = 1) -> MetricCollection:
    """Instantiate metrics from Hydra config."""
    if not hasattr(cfg, "metrics") or cfg.metrics is None:
        raise ValueError("cfg.metrics is not defined. Please provide metrics in your config.")
    
    metrics_dict = {}
    from functools import partial
    for name, metric_cfg in cfg.metrics.items():
        metric = instantiate(metric_cfg)
        if isinstance(metric, partial):
            try:
                metric = metric(num_classes=num_classes)
            except TypeError:
                metric = metric()
        metrics_dict[name] = metric
    return MetricCollection(metrics_dict)


class TimeSeriesDataModule(pl.LightningDataModule):
    """
    Generic DataModule for dict-style time-series datasets.

    - Instantiates cfg.dataset for train/val/test.
    - Applies the same preprocessing stack as train_naive (via apply_preprocessing).
    - Exposes num_classes / sequence_length / num_features.
    - Uses a single collate that:
        * concatenates temporal modalities into (B, F_ts, T)
        * concatenates static modalities into (B, S)
        * leaves extras as a list[dict]
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

    def _subsample_split(self, ds, split: str):
        """
        Optionally subsample a split according to cfg.subsample.<split>.
        """
        from cropbench.training.utils import subsample_split
        return subsample_split(ds, self.cfg, split)

    def _resolve_dataset_attr(self, ds, attr: str, default: Any) -> Any:
        """Walk wrappers until an attribute is found."""
        from cropbench.training.utils import resolve_dataset_attr
        return resolve_dataset_attr(ds, attr, default)

    def setup(self, stage: Optional[str] = None) -> None:

        for split in ["train", "val", "test"]:
            # we do this to only compute the splits once (.fit also calls setup, and we call it manually before training)
            if self.train_ds is not None and split == "train":
                continue
            if self.val_ds is not None and split == "val":
                continue
            if self.test_ds is not None and split == "test":
                continue

            dataset_cfg = OmegaConf.to_container(self.cfg.dataset, resolve=True)
            dataset_cfg.pop("modality_roles", None) # pop modality roles since this doesnt exist in the dataset class
            ds = instantiate(dataset_cfg, split=split)
            ds = apply_preprocessing(ds, self.cfg, split=split)
            ds = self._subsample_split(ds, split)

            if split == "train":
                self.train_ds = ds
            elif split == "val":
                self.val_ds = ds
            elif split == "test":
                self.test_ds = ds

        if stage == "fit":
            logger.info(f"Train dataset length: {len(self.train_ds)}")
            logger.info(f"Val dataset length: {len(self.val_ds)}")
        elif stage == "test":
            logger.info(f"Test dataset length: {len(self.test_ds)}")

        self.num_classes = self._resolve_dataset_attr(self.train_ds, "num_classes", 1)
        self.sequence_length = self._resolve_dataset_attr(
            self.train_ds, "sequence_length", 0
        )
        self.num_features = self._resolve_dataset_attr(
            self.train_ds, "num_features", 0
        )  # dataset metadata
        # Modality roles are used to group features into temporal and static modalities.
        # They are only used by deep learning models (LSTM, Transformer, CropFM) and not by naive models.
        cfg_modality_roles = self.cfg.dataset.get("modality_roles", None)
        if cfg_modality_roles is None:
            raise ValueError(
                "modality_roles is not defined in dataset config. Please specify modality roles for this dataset."
            )
        self.modality_roles = OmegaConf.to_container(cfg_modality_roles, resolve=True)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
        )

def _infer_num_classes(backbone: torch.nn.Module) -> int:
    nc = getattr(backbone, "num_classes", None)
    if nc is not None:
        return int(nc)

    # Some backbones (e.g. CropFMBackbonePooled) do not expose num_classes
    # directly but do have a final classification head.
    head = getattr(backbone, "head", None)
    out_features = getattr(head, "out_features", None)
    if out_features is not None:
        return int(out_features)

    raise ValueError(
        "Classification requires a class count; set backbone.num_classes or provide "
        "a head with out_features."
    )

import math

class CosineAnnealingWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(
        self,
        optimizer,
        warmup_epochs: int,
        total_epochs: int,
        max_lr: float,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.max_lr = max_lr
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        epoch = self.last_epoch
        if epoch < self.warmup_epochs:
            # Linear warmup
            alpha = epoch / max(1, self.warmup_epochs)
            return [self.min_lr + alpha * (self.max_lr - self.min_lr) for _ in self.base_lrs]
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            progress = min(1.0, max(0.0, progress))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return [self.min_lr + cosine_decay * (self.max_lr - self.min_lr) for _ in self.base_lrs]


class SequenceLightningModule(pl.LightningModule):
    """
    LightningModule for sequence models that wrap LSTMBaseline / TransformerBaseline.

    Expects batches from a DataModule whose datasets return (x, y, extras):
    - For now we assume x is a tensor of shape (B, F, T) and convert to (B, T, F).
    - Static features and dict-style inputs can be added later if needed.
    """

    def __init__(
        self,
        backbone: torch.nn.Module,
        task_type: str = "regression",
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        cfg: DictConfig = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["backbone"])
        self.backbone = backbone
        self.task_type = task_type
        self.lr = lr
        self.weight_decay = weight_decay
        self.cfg = cfg

        if task_type == "regression":
            self.loss_fn = torch.nn.MSELoss()
            self.train_reg_metrics = _get_metrics_from_cfg(cfg)
            self.val_reg_metrics = _get_metrics_from_cfg(cfg)
            self.test_reg_metrics = _get_metrics_from_cfg(cfg)
        else:
            self.loss_fn = torch.nn.CrossEntropyLoss()
            nc = _infer_num_classes(backbone)
            self.train_cls_metrics = _get_metrics_from_cfg(cfg, num_classes=nc)
            self.val_cls_metrics = _get_metrics_from_cfg(cfg, num_classes=nc)
            self.test_cls_metrics = _get_metrics_from_cfg(cfg, num_classes=nc)

        # Raw test predictions/targets collected for walk-forward global metric computation.
        self._test_preds: List[torch.Tensor] = []
        self._test_targets: List[torch.Tensor] = []

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        extras: Dict[str, Any],
    ) -> torch.Tensor:

        return self.backbone(x_dict, extras, self.trainer.datamodule.modality_roles)

    def _step(self, batch: Tuple[Any, ...], stage: str) -> torch.Tensor:
        x_dict, y, extras = batch
        x_dict = dict(x_dict)

        # Convert static features from 3D to 2D if they are repeated across time
        # (mainly to handle yieldsat which repeats static modalities across timesteps).
        modality_roles = None
        if self.trainer is not None and getattr(self.trainer, "datamodule", None) is not None:
            modality_roles = getattr(self.trainer.datamodule, "modality_roles", None)

        if modality_roles is not None:
            for key in modality_roles.get("static", []):
                if key in x_dict and x_dict[key].dim() == 3:
                    x_dict[key] = x_dict[key][:, :, 0]

        # x_dict is a dictionary of tensors with time at the last axis.
        # we need to convert it to a tensor of shape (B, T, F)
        # we leave static features as is i.e (B, S)
        for key, value in x_dict.items():
            if value.dim() == 3:
                x_dict[key] = value.permute(0, 2, 1)

        logits = self.forward(x_dict, extras)

        if self.task_type == "regression":
            loss = self.loss_fn(logits, y.float())
            pred, tgt = _prep_regression_preds_targets(logits, y)
            if stage == "train":
                self.train_reg_metrics.update(pred, tgt)
            elif stage == "val":
                self.val_reg_metrics.update(pred, tgt)
            elif stage == "test":
                self.test_reg_metrics.update(pred, tgt)
                self._test_preds.append(pred.detach().cpu())
                self._test_targets.append(tgt.detach().cpu())
        else:
            loss = self.loss_fn(logits, y.long())
            tgt = y.detach().long()
            if tgt.dim() > 1:
                tgt = tgt.squeeze(-1)
            if stage == "train":
                self.train_cls_metrics.update(logits.detach(), tgt)
            elif stage == "val":
                self.val_cls_metrics.update(logits.detach(), tgt)
            elif stage == "test":
                self.test_cls_metrics.update(logits.detach(), tgt)

        return loss

    def _log_reg_epoch_metrics(self, stage: str) -> None:
        if self.task_type != "regression":
            return
        coll = {
            "train": self.train_reg_metrics,
            "val": self.val_reg_metrics,
            "test": self.test_reg_metrics,
        }[stage]
        out = coll.compute()
        for k, v in out.items():
            self.log(
                f"{stage}_{k}",
                v,
                prog_bar=(stage != "train" and k == "rmse"),
                on_epoch=True,
                on_step=False,
            )
        coll.reset()

    def _log_cls_epoch_metrics(self, stage: str) -> None:
        if self.task_type != "classification":
            return
        coll = {
            "train": self.train_cls_metrics,
            "val": self.val_cls_metrics,
            "test": self.test_cls_metrics,
        }[stage]
        out = coll.compute()
        for k, v in out.items():
            if v.numel() > 1:
                for i, val in enumerate(v):
                    self.log(
                        f"{stage}_{k}_class_{i}",
                        val,
                        prog_bar=False,
                        on_epoch=True,
                        on_step=False,
                    )
            else:
                self.log(
                    f"{stage}_{k}",
                    v,
                    prog_bar=(stage != "train" and k == "accuracy"),
                    on_epoch=True,
                    on_step=False,
                )
        coll.reset()

    def on_train_epoch_end(self) -> None:
        self._log_reg_epoch_metrics("train")
        self._log_cls_epoch_metrics("train")

    def on_validation_epoch_end(self) -> None:
        self._log_reg_epoch_metrics("val")
        self._log_cls_epoch_metrics("val")

    def on_test_epoch_start(self) -> None:
        self._test_preds = []
        self._test_targets = []

    def on_test_epoch_end(self) -> None:
        self._log_reg_epoch_metrics("test")
        self._log_cls_epoch_metrics("test")

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch, batch_idx: int) -> None:
        self._step(batch, "test")

    def configure_optimizers(self):
        opt_type = self.cfg.trainer.get("optimizer_type", "adam")
        if str(opt_type).lower() == "adamw":
            optimizer = torch.optim.AdamW(
                self.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
        else:
            optimizer = torch.optim.Adam(
                self.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )

        if self.cfg.trainer.get("use_scheduler", False):
            sched_cfg = self.cfg.trainer.scheduler
            scheduler = CosineAnnealingWarmupScheduler(
                optimizer,
                warmup_epochs=sched_cfg.warmup_epochs,
                total_epochs=sched_cfg.total_epochs,
                max_lr=self.lr,
                min_lr=sched_cfg.get("min_lr", 1e-6),
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                }
            }
        return optimizer


class FMLightningModule(pl.LightningModule):
    """
    LightningModule for foundation-model style backbones such as CropFMBackbonePooled.

    Expects batches of the form (batch_modalities, y, extras) where
    batch_modalities is a dict mapping modality name to a dict with at least:
      - 'data': tensor of shape (B, T, D) or (B, 1, D) for static modalities.
    """

    def __init__(
        self,
        backbone: CropFMBackbonePooled,
        task_type: str = "regression",
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        cfg: DictConfig = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["backbone"])
        self.backbone = backbone
        self.task_type = task_type
        self.lr = lr
        self.weight_decay = weight_decay
        self.cfg = cfg
        if task_type == "regression":
            self.loss_fn = torch.nn.MSELoss()
            self.train_reg_metrics = _get_metrics_from_cfg(cfg)
            self.val_reg_metrics = _get_metrics_from_cfg(cfg)
            self.test_reg_metrics = _get_metrics_from_cfg(cfg)
        else:
            self.loss_fn = torch.nn.CrossEntropyLoss()
            nc = _infer_num_classes(backbone)
            self.train_cls_metrics = _get_metrics_from_cfg(cfg, num_classes=nc)
            self.val_cls_metrics = _get_metrics_from_cfg(cfg, num_classes=nc)
            self.test_cls_metrics = _get_metrics_from_cfg(cfg, num_classes=nc)

        # Raw test predictions/targets collected for walk-forward global metric computation.
        self._test_preds: List[torch.Tensor] = []
        self._test_targets: List[torch.Tensor] = []

    def forward(
        self, x_dict: Dict[str, torch.Tensor], extras: Dict[str, Any]
    ) -> torch.Tensor:
        return self.backbone(x_dict, extras)

    def _step(
        self,
        batch: Tuple[Dict[str, Dict[str, torch.Tensor]], torch.Tensor, Any],
        stage: str,
    ) -> torch.Tensor:
        x_dict, y, extras = batch
        logits = self.forward(x_dict, extras)

        # For regression with a single output, squeeze the last dimension.
        if (
            self.task_type == "regression"
            and logits.dim() == 2
            and logits.size(-1) == 1
        ):
            logits = logits.squeeze(-1)

        if self.task_type == "regression":
            loss = self.loss_fn(logits, y.float())
            pred, tgt = _prep_regression_preds_targets(logits, y)
            if stage == "train":
                self.train_reg_metrics.update(pred, tgt)
            elif stage == "val":
                self.val_reg_metrics.update(pred, tgt)
            elif stage == "test":
                self.test_reg_metrics.update(pred, tgt)
                self._test_preds.append(pred.detach().cpu())
                self._test_targets.append(tgt.detach().cpu())
        else:
            loss = self.loss_fn(logits, y.long())
            tgt = y.detach().long()
            if tgt.dim() > 1:
                tgt = tgt.squeeze(-1)
            if stage == "train":
                self.train_cls_metrics.update(logits.detach(), tgt)
            elif stage == "val":
                self.val_cls_metrics.update(logits.detach(), tgt)
            elif stage == "test":
                self.test_cls_metrics.update(logits.detach(), tgt)

        return loss

    def _log_reg_epoch_metrics(self, stage: str) -> None:
        if self.task_type != "regression":
            return
        coll = {
            "train": self.train_reg_metrics,
            "val": self.val_reg_metrics,
            "test": self.test_reg_metrics,
        }[stage]
        out = coll.compute()
        for k, v in out.items():
            self.log(
                f"{stage}_{k}",
                v,
                prog_bar=(stage != "train" and k == "rmse"),
                on_epoch=True,
                on_step=False,
            )
        coll.reset()

    def _log_cls_epoch_metrics(self, stage: str) -> None:
        if self.task_type != "classification":
            return
        coll = {
            "train": self.train_cls_metrics,
            "val": self.val_cls_metrics,
            "test": self.test_cls_metrics,
        }[stage]
        out = coll.compute()
        for k, v in out.items():
            if v.numel() > 1:
                for i, val in enumerate(v):
                    self.log(
                        f"{stage}_{k}_class_{i}",
                        val,
                        prog_bar=False,
                        on_epoch=True,
                        on_step=False,
                    )
            else:
                self.log(
                    f"{stage}_{k}",
                    v,
                    prog_bar=(stage != "train" and k == "accuracy"),
                    on_epoch=True,
                    on_step=False,
                )
        coll.reset()

    def on_train_epoch_end(self) -> None:
        # log LR here to ensure it's grouped with other training metrics
        finetune_method = getattr(self.backbone, "finetune_method", "full")
        warmup_epochs = self.cfg.trainer.get("warmup_epochs", 0)
        if finetune_method != "full":
            new_lr = self.cfg.trainer.get("lr", self.lr)
        else:
            if self.current_epoch < warmup_epochs:
                new_lr = self.cfg.trainer.stage1.lr
            else:
                new_lr = self.cfg.trainer.stage2.lr
        self.log("lr", new_lr, prog_bar=True, on_step=False, on_epoch=True)

        self._log_reg_epoch_metrics("train")
        self._log_cls_epoch_metrics("train")

    def on_validation_epoch_end(self) -> None:
        self._log_reg_epoch_metrics("val")
        self._log_cls_epoch_metrics("val")

    def on_test_epoch_start(self) -> None:
        self._test_preds = []
        self._test_targets = []

    def on_test_epoch_end(self) -> None:
        self._log_reg_epoch_metrics("test")
        self._log_cls_epoch_metrics("test")

    def on_train_epoch_start(self) -> None:
        # If the backbone specifies a finetuning method (e.g. lora, linear_probing),
        # we respect its internal freeze setup and skip progressive unfreezing.
        finetune_method = getattr(self.backbone, "finetune_method", "full")
        warmup_epochs = self.cfg.trainer.get("warmup_epochs", 0)

        if finetune_method == "full":
            if warmup_epochs == 0:
                # No warmup: everything trainable from the start
                self.backbone.unfreeze_all()
            elif self.current_epoch < warmup_epochs:
                # Stage 1: train head + adapters only, keeping encoder and tokenizers frozen
                self.backbone.freeze_all()
                self.backbone.unfreeze_head()
            else:
                self.backbone.unfreeze_all()

        # --- epoch-based LR schedule ---
        if self.trainer is not None:
            optimizer = self.trainer.optimizers[0]
            
            if finetune_method != "full":
                # For specific finetuning methods, we use the base learning rate
                new_lr = self.cfg.trainer.get("lr", self.lr)
            else:
                if self.current_epoch < warmup_epochs:
                    new_lr = self.cfg.trainer.stage1.lr
                else:
                    new_lr = self.cfg.trainer.stage2.lr

            for pg in optimizer.param_groups:
                pg["lr"] = new_lr

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch, batch_idx: int) -> None:
        self._step(batch, "test")

    def configure_optimizers(self):
        finetune_method = getattr(self.backbone, "finetune_method", "full")
        if finetune_method != "full":
            lr = self.cfg.trainer.get("lr", self.lr)
        else:
            lr = self.cfg.trainer.stage1.lr

        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=lr,
            weight_decay=self.weight_decay,
        )
        return optimizer
