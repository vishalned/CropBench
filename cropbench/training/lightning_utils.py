from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR, ConstantLR

from cropbench.transforms import (
    SpatialFlatteningDataset,
    TemporalAggregationDataset,
    NormalizedDataset,
    compute_dataset_stats,
)
from cropbench.training.metrics import get_default_metrics
from cropbench.datasets import CYBenchYieldDataset
from cropbench.datasets.cybench import (
    TIME_SERIES_PREDICTORS,
    SOIL_PROPERTIES,
    LOCATION_PROPERTIES,
)
from cropbench.models import CropFMBackbonePooled


@dataclass
class PreprocessingConfig:
    spatial_flatten: bool
    temporal_freq: Optional[str]
    temporal_strategy: str
    normalize: bool
    normalize_stats_path: Optional[str]
    force_recompute: bool


def apply_preprocessing(ds, cfg: DictConfig):
    """
    Mirror the preprocessing logic from train_naive.apply_preprocessing,
    so that naive baselines and Lightning models see the same data.
    """
    spatial_cfg = cfg.preprocessing.spatial
    temporal_cfg = cfg.preprocessing.temporal
    normalize_cfg = cfg.preprocessing.normalize

    if spatial_cfg.get("use_spatial_flatten"):
        ds = SpatialFlatteningDataset(ds)

    if temporal_cfg.get("use_temporal_freq"):
        ds = TemporalAggregationDataset(
            ds,
            freq=temporal_cfg.get("use_temporal_freq"),
            strategy=temporal_cfg.get("use_temporal_strategy", "mean"),
        )

    if normalize_cfg.get("use_normalize"):
        # If the stats_path is not set, use the root of the dataset
        if normalize_cfg.get("normalize_stats_path") is None:
            normalize_cfg.normalize_stats_path = (
                Path(cfg.dataset.root_dir) / "train_normalizer_stats.json"
            )
        stats_path = str(normalize_cfg.get("normalize_stats_path"))
        compute_dataset_stats(
            ds,
            path=stats_path,
            force_recompute=normalize_cfg.get("force_recompute"),
        )
        ds = NormalizedDataset(ds, stats_path)

    return ds


class TimeSeriesDataModule(pl.LightningDataModule):
    """
    Generic DataModule that:
    - Instantiates cfg.dataset for train/val/test,
    - Applies the same preprocessing stack as train_naive,
    - Exposes num_classes / sequence_length / num_features.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

    def setup(self, stage: Optional[str] = None) -> None:
        splits: Dict[str, Any] = {}
        for split in ["train", "val", "test"]:
            ds = instantiate(self.cfg.dataset, split=split)
            ds = apply_preprocessing(ds, self.cfg)
            splits[split] = ds

        self.train_ds = splits["train"]
        self.val_ds = splits["val"]
        self.test_ds = splits["test"]

        self.num_classes = getattr(self.train_ds, "num_classes", 1)
        self.sequence_length = getattr(self.train_ds, "sequence_length", 0)
        self.num_features = getattr(self.train_ds, "num_features", 0)

    def _get_collate_fn(self):
        """
        Choose a collate_fn when needed.

        For CYBench, the default PyTorch collate cannot handle datetime64 dates
        in extras; we provide a custom collate that:
        - stacks only numeric feature tensors into (B, F, T),
        - leaves extras as a simple list of dicts.
        """
        base = self.train_ds
        while hasattr(base, "_dataset"):
            base = base._dataset

        if isinstance(base, CYBenchYieldDataset):

            def cybench_collate(
                batch: List[Tuple[Dict[str, torch.Tensor], torch.Tensor, Dict[str, Any]]]
            ):
                xs: List[torch.Tensor] = []
                statics: List[torch.Tensor] = []
                ys: List[torch.Tensor] = []
                extras_list: List[Dict[str, Any]] = []

                for x_dict, y, extras in batch:
                    # x_dict: {feature_name: tensor}
                    temporal_parts: List[torch.Tensor] = []
                    static_parts: List[torch.Tensor] = []

                    for key in sorted(x_dict.keys()):
                        v = x_dict[key]
                        if not isinstance(v, torch.Tensor):
                            v = torch.as_tensor(v)

                        if key in TIME_SERIES_PREDICTORS:
                            # Temporal series: expect 1D (T,)
                            if v.dim() != 1:
                                raise RuntimeError(
                                    f"Expected 1D temporal tensor for '{key}', got shape {tuple(v.shape)}"
                                )
                            temporal_parts.append(v.unsqueeze(1))  # (T, 1)
                        elif key in SOIL_PROPERTIES or key in LOCATION_PROPERTIES:
                            # Static features: treat as scalars
                            if v.dim() == 0:
                                static_parts.append(v.view(1))  # (1,)
                            elif v.dim() == 1 and v.numel() == 1:
                                static_parts.append(v.view(1))
                            else:
                                raise RuntimeError(
                                    f"Expected scalar static tensor for '{key}', got shape {tuple(v.shape)}"
                                )

                    if not temporal_parts:
                        raise RuntimeError(
                            "CYBench collate: no temporal features found in x_dict."
                        )

                    # Temporal: (T, F_ts) -> (F_ts, T)
                    x_ts = torch.cat(temporal_parts, dim=1)
                    xs.append(x_ts.transpose(0, 1))

                    # Static: (S,)
                    if static_parts:
                        static_vec = torch.cat(static_parts, dim=0)
                    else:
                        static_vec = torch.empty(0, dtype=torch.float32)
                    statics.append(static_vec)

                    ys.append(y)
                    extras_list.append(extras)

                x_batch = torch.stack(xs, dim=0)  # (B, F_ts, T)
                static_batch = torch.stack(statics, dim=0)  # (B, S)
                y_batch = torch.stack(ys, dim=0)
                return x_batch, static_batch, y_batch, extras_list

            return cybench_collate

        # Default: let PyTorch use its standard collate
        return None

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            collate_fn=self._get_collate_fn(),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            collate_fn=self._get_collate_fn(),
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            collate_fn=self._get_collate_fn(),
        )


class FMDataModule(pl.LightningDataModule):
    """
    DataModule for foundation-model style backbones such as CropFM.

    It expects datasets to return (x_dict, y, extras) where x_dict is a dict of
    0D/1D tensors, and uses a config-driven modality specification to group
    variables into per-modality tensors suitable for CropFMBackbonePooled.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

    def setup(self, stage: Optional[str] = None) -> None:
        splits: Dict[str, Any] = {}
        for split in ["train", "val", "test"]:
            ds = instantiate(self.cfg.dataset, split=split)
            # Reuse the same preprocessing stack (including normalization)
            # as the naive / sequence baselines so that CropFM sees
            # normalized CYBench features too.
            ds = apply_preprocessing(ds, self.cfg)
            splits[split] = ds

        self.train_ds = splits["train"]
        self.val_ds = splits["val"]
        self.test_ds = splits["test"]

        self.num_classes = getattr(self.train_ds, "num_classes", 1)

    def _get_collate_fn(self):
        base = self.train_ds
        while hasattr(base, "_dataset"):
            base = base._dataset

        if isinstance(base, CYBenchYieldDataset):
            return self._get_cybench_fm_collate()

        raise RuntimeError(
            "FMDataModule currently supports only CYBenchYieldDataset. "
            f"Got base dataset type: {type(base)}"
        )

    def _get_cybench_fm_collate(self):
        """
        Build a collate_fn that groups CYBench features into modalities based
        on cfg.model.modalities_config.
        """
        model_cfg = self.cfg.model
        if not hasattr(model_cfg, "modalities_config"):
            raise ValueError(
                "FMDataModule requires cfg.model.modalities_config to be defined "
                "for CYBench datasets."
            )

        modalities_cfg = model_cfg.modalities_config
        if "modality_list" in modalities_cfg:
            modalities_cfg = modalities_cfg["modality_list"]

        def collate(
            batch: List[Tuple[Dict[str, torch.Tensor], torch.Tensor, Dict[str, Any]]]
        ):
            x_list, y_list, extras_list = zip(*batch)
            B = len(x_list)

            batch_modalities: Dict[str, Dict[str, torch.Tensor]] = {}

            for modality_name, cfg in modalities_cfg.items():
                variables = cfg.get("variables", [])
                if not variables:
                    raise ValueError(
                        f"Modality '{modality_name}' has empty 'variables' list in "
                        "modalities_config."
                    )

                first_sample = x_list[0]
                if variables[0] not in first_sample:
                    raise KeyError(
                        f"Variable '{variables[0]}' for modality '{modality_name}' "
                        "not found in CYBench x_dict."
                    )

                first_tensor = first_sample[variables[0]]

                # Temporal modality: all variables are 1D tensors of same length.
                if isinstance(first_tensor, torch.Tensor) and first_tensor.dim() == 1:
                    T = first_tensor.shape[0]
                    D = len(variables)
                    data = torch.zeros(B, T, D, dtype=torch.float32)
                    for i, x_dict in enumerate(x_list):
                        for j, var in enumerate(variables):
                            v = x_dict[var]
                            if not isinstance(v, torch.Tensor):
                                v = torch.tensor(v, dtype=torch.float32)
                            if v.dim() == 0:
                                data[i, :, j] = v
                            elif v.dim() == 1 and v.shape[0] == T:
                                data[i, :, j] = v
                            else:
                                raise RuntimeError(
                                    f"Unexpected shape {tuple(v.shape)} for variable "
                                    f"'{var}' in modality '{modality_name}'. "
                                    f"Expected 1D tensor of length {T} or scalar."
                                )

                    batch_modalities[modality_name] = {"data": data}

                # Static modality: treat variables as scalars per sample.
                else:
                    D = len(variables)
                    data = torch.zeros(B, 1, D, dtype=torch.float32)
                    for i, x_dict in enumerate(x_list):
                        for j, var in enumerate(variables):
                            v = x_dict[var]
                            if not isinstance(v, torch.Tensor):
                                v = torch.tensor(v, dtype=torch.float32)
                            if v.dim() == 0:
                                data[i, 0, j] = v
                            else:
                                data[i, 0, j] = v.view(-1)[0]

                    batch_modalities[modality_name] = {"data": data}

            y_batch = torch.stack(y_list, dim=0)
            return batch_modalities, y_batch, list(extras_list)

        return collate

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            collate_fn=self._get_collate_fn(),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            collate_fn=self._get_collate_fn(),
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            collate_fn=self._get_collate_fn(),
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
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["backbone"])
        self.backbone = backbone
        self.task_type = task_type
        self.lr = lr
        self.weight_decay = weight_decay

        self.metrics = get_default_metrics(task_type)
        if task_type == "regression":
            self.loss_fn = torch.nn.MSELoss()
        else:
            self.loss_fn = torch.nn.CrossEntropyLoss()

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        x_static: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.backbone(x, lengths=lengths, x_static=x_static)

    def _step(self, batch: Tuple[Any, ...], stage: str) -> torch.Tensor:
        # Support batches with or without static features:
        # - (x, y, extras)
        # - (x, x_static, y, extras)
        if len(batch) == 4:
            x, x_static, y, extras = batch
        elif len(batch) == 3:
            x, y, extras = batch
            x_static = None
        else:
            raise RuntimeError(f"Unexpected batch structure with length {len(batch)}")

        # For most time-series datasets (Phenology / Yieldmapping / CYBench collate),
        # x is a tensor of shape (B, F, T). Convert to (B, T, F) for the backbone.
        if isinstance(x, torch.Tensor) and x.dim() == 3:
            x_seq = x.permute(0, 2, 1)  # (B, T, F)
            lengths = None
        else:
            raise NotImplementedError(
                "SequenceLightningModule currently expects x to be a tensor of shape (B, F, T)."
            )

        logits = self.forward(x_seq, lengths=lengths, x_static=x_static)

        if self.task_type == "regression":
            loss = self.loss_fn(logits, y.float())
        else:
            loss = self.loss_fn(logits, y.long())

        # Compute metrics
        for name, fn in self.metrics.items():
            value = fn(logits.detach(), y.detach())
            self.log(
                f"{stage}_{name}",
                value,
                prog_bar=(stage != "train"),
                on_step=False,
                on_epoch=True,
            )

        return loss
        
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
        self.metrics = get_default_metrics(task_type)
        if task_type == "regression":
            self.loss_fn = torch.nn.MSELoss()
        else:
            self.loss_fn = torch.nn.CrossEntropyLoss()

    def forward(self, batch_modalities: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
        return self.backbone(batch_modalities)

    def _step(
        self,
        batch: Tuple[Dict[str, Dict[str, torch.Tensor]], torch.Tensor, Any],
        stage: str,
    ) -> torch.Tensor:
        batch_modalities, y, extras = batch
        logits = self.forward(batch_modalities)

        # For regression with a single output, squeeze the last dimension.
        if self.task_type == "regression" and logits.dim() == 2 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)

        if self.task_type == "regression":
            loss = self.loss_fn(logits, y.float())
        else:
            loss = self.loss_fn(logits, y.long())

        for name, fn in self.metrics.items():
            value = fn(logits.detach(), y.detach())
            self.log(
                f"{stage}_{name}",
                value,
                prog_bar=(stage != "train"),
                on_step=False,
                on_epoch=True,
            )

        return loss

    def on_train_epoch_start(self) -> None:
        warmup_epochs = self.cfg.trainer.warmup_epochs

        if warmup_epochs == 0:
            # No warmup: everything trainable from the start
            self.backbone.unfreeze_tokenizer()
            self.backbone.head.requires_grad_(True)
            self.backbone.unfreeze_encoder()
            return

        if self.current_epoch < warmup_epochs:
            # Stage 1: train head + tokenizer only
            self.backbone.unfreeze_tokenizer()
            self.backbone.head.requires_grad_(True)
            self.backbone.freeze_encoder()
        else:
            # Stage 2: fine-tune everything
            self.backbone.unfreeze_tokenizer()
            self.backbone.head.requires_grad_(True)
            self.backbone.unfreeze_encoder()

        # --- epoch-based LR schedule ---
        if self.trainer is not None:
            optimizer = self.trainer.optimizers[0]
            if self.current_epoch < warmup_epochs:
                new_lr = self.cfg.trainer.stage1.lr
            else:
                new_lr = self.cfg.trainer.stage2.lr

            for pg in optimizer.param_groups:
                pg["lr"] = new_lr

            # optional: log LR to Lightning
            self.log("lr", new_lr, prog_bar=True, on_step=False, on_epoch=True)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch, batch_idx: int) -> None:
        self._step(batch, "test")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.cfg.trainer.stage1.lr,
            weight_decay=self.weight_decay,
        )
        return optimizer

   