from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, List
from loguru import logger

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Subset
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score

from cropbench.training.utils import apply_preprocessing

from cropbench.datasets import CYBenchYieldDataset
from cropbench.models import CropFMBackbonePooled
from cropbench.MODALITY_ROLES import MODALITY_ROLES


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


# lets define a new timeseriesdatamodule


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

    def _maybe_subsample_split(self, ds, split: str):
        """
        Optionally subsample a split according to cfg.subsample.<split>.

        Expected config shape:
            subsample:
              train: null  # or int
              val: null    # or int
              test: null   # or int
        """
        subsample_cfg = getattr(self.cfg, "subsample", None)
        if subsample_cfg is None:
            return ds

        max_samples = subsample_cfg.get(split, None)
        if max_samples is None:
            return ds

        max_samples = int(max_samples)
        if max_samples <= 0:
            raise ValueError(
                f"Invalid subsample.{split}={max_samples}. Expected a positive integer or null."
            )

        n_total = len(ds)
        n_keep = min(max_samples, n_total)
        if n_keep == n_total:
            return ds

        # Deterministic split-wise subsampling controlled by cfg.seed.
        split_seed_offsets = {"train": 0, "val": 1, "test": 2}
        base_seed = int(getattr(self.cfg, "seed", 42))
        gen = torch.Generator()
        gen.manual_seed(base_seed + split_seed_offsets.get(split, 0))
        indices = torch.randperm(n_total, generator=gen)[:n_keep].tolist()
        logger.info(
            "Subsampling '{}' split: {} -> {} samples (cfg.subsample.{})",
            split,
            n_total,
            n_keep,
            split,
        )
        return Subset(ds, indices)

    def _next_wrapped_dataset(self, ds):
        """Step through known dataset wrappers."""
        if isinstance(ds, Subset):
            return ds.dataset
        if hasattr(ds, "_dataset"):
            return ds._dataset
        return None

    def _resolve_dataset_attr(self, ds, attr: str, default: Any) -> Any:
        """Walk wrappers until an attribute is found."""
        cur = ds
        while cur is not None:
            if hasattr(cur, attr):
                return getattr(cur, attr)
            cur = self._next_wrapped_dataset(cur)
        return default

    def setup(self, stage: Optional[str] = None) -> None:

        for split in ["train", "val", "test"]:
            # we do this to only compute the splits once (.fit also calls setup, and we call it manually before training)
            if self.train_ds is not None and split == "train":
                continue
            if self.val_ds is not None and split == "val":
                continue
            if self.test_ds is not None and split == "test":
                continue

            ds = instantiate(self.cfg.dataset, split=split)
            ds = apply_preprocessing(ds, self.cfg, split=split)
            ds = self._maybe_subsample_split(ds, split)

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
        self.modality_roles = (
            self._get_modality_roles()
        )  # groupings of features into temporal and static modalities

    def _get_modality_roles(self) -> Dict[str, List[str]]:
        base = self.train_ds
        while hasattr(base, "_dataset") or isinstance(base, Subset):
            if hasattr(base, "_dataset"):
                base = base._dataset
            elif isinstance(base, Subset):
                base = base.dataset
            else:
                break
            cls_name = type(base).__name__
            if cls_name in MODALITY_ROLES:
                return MODALITY_ROLES[cls_name]

        # fall back if the current class is in MODALITY_ROLES
        cls_name = type(base).__name__
        if cls_name in MODALITY_ROLES:
            return MODALITY_ROLES[cls_name]

        raise ValueError(f"No modality roles found for dataset type: {type(base)}")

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

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        extras: Dict[str, Any],
    ) -> torch.Tensor:

        return self.backbone(x_dict, extras, self.trainer.datamodule.modality_roles)

    def _step(self, batch: Tuple[Any, ...], stage: str) -> torch.Tensor:
        x_dict, y, extras = batch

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
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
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
