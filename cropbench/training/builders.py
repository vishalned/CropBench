"""
Builder utilities for CropBench training:

- Dataset construction (train/val/test) from Hydra config
- DataLoader construction with optional seq_length handling
- Lightning module construction for LSTM / Transformer baselines
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, random_split, Subset

from omegaconf import DictConfig
from loguru import logger

from cropbench.datasets import (
    BreizhCropDataset,
    CYBenchYieldDataset,
    AfricaCropTypeMappingDataset,
    PhenologyTimeSeriesConfig,
    PhenologyTimeSeriesDataset,
    YieldMappingConfig,
    YieldMappingDataset,
)
from cropbench.transforms import (
    TimeSeriesFeatureNormalizer,
    fit_normalizer_from_dataset,
    NormalizedDataset,
)
from cropbench.training.modules import TimeSeriesLightningModule
from cropbench.models import LSTMBaseline, TransformerBaseline


def infer_task_and_num_classes(dataset: Any, model_task: str) -> Tuple[str, int]:
    """
    Infer task type ("regression"/"classification") and num_classes from dataset.
    """
    task = model_task.lower()
    if task not in {"regression", "classification"}:
        raise ValueError(f"Unknown task='{model_task}'. Use 'regression' or 'classification'.")

    num_classes = getattr(dataset, "num_classes", 1)
    # For regression we conventionally use num_classes=1 in CropBench
    if task == "regression":
        num_classes = 1
    return task, num_classes


def wrap_and_split_time_series_dataset(
    base_dataset: Dataset,
    split_cfg: Dict[str, Any],
    normalize: bool,
    seq_length_key: Optional[str] = None,
    cache_path: Optional[str] = None,
) -> Tuple[Dataset, Dataset, Dataset, Optional[TimeSeriesFeatureNormalizer]]:
    """
    For datasets that return (x: (T,F), y, extras), create train/val/test splits and
    optionally apply global normalization over features.
    """
    N = len(base_dataset)
    logger.debug(
        "Splitting time-series dataset (N={}) into train/val/test with fractions "
        "train={:.2f}, val={:.2f}, test={:.2f}.",
        N,
        float(split_cfg.get("train_frac", 0.7)),
        float(split_cfg.get("val_frac", 0.15)),
        float(split_cfg.get("test_frac", 0.15)),
    )
    train_frac = float(split_cfg.get("train_frac", 0.7))
    val_frac = float(split_cfg.get("val_frac", 0.15))
    test_frac = float(split_cfg.get("test_frac", 0.15))
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train/val/test fractions must sum to 1.0")

    n_train = int(N * train_frac)
    n_val = int(N * val_frac)
    n_test = N - n_train - n_val

    train_ds, val_ds, test_ds = random_split(
        base_dataset,
        [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(0),
    )

    normalizer: Optional[TimeSeriesFeatureNormalizer] = None
    if normalize:
        logger.debug(
            "Computing feature normalization statistics (or loading from cache='{}').",
            cache_path,
        )
        normalizer = fit_normalizer_from_dataset(
            train_ds,
            seq_length_key=seq_length_key,
            cache_path=cache_path,
        )
        train_ds = NormalizedDataset(train_ds, normalizer)
        val_ds = NormalizedDataset(val_ds, normalizer)
        test_ds = NormalizedDataset(test_ds, normalizer)

    return train_ds, val_ds, test_ds, normalizer


def collate_time_series_batch(
    batch: List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]],
    seq_length_key: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Collate function for datasets returning (x: (T,F), y, extras).
    Handles optional per-sample seq_length (YieldMapping-style padding).
    """
    xs = [b[0] for b in batch]
    ys = [b[1] for b in batch]
    extras_list = [b[2] for b in batch]

    x_padded = torch.stack(xs, dim=0)  # (B, T, F)
    y_tensor = torch.stack(ys, dim=0).float().view(-1)

    lengths: Optional[torch.Tensor] = None
    if seq_length_key is not None:
        seqs: List[int] = []
        for e in extras_list:
            if seq_length_key in e:
                seqs.append(int(e[seq_length_key]))
        if len(seqs) == len(batch):
            lengths = torch.tensor(seqs, dtype=torch.long)

    return x_padded, y_tensor, lengths


def build_datasets(cfg: DictConfig):
    """
    Build train/val/test datasets according to cfg.dataset.*.
    """
    ds_cfg = cfg.dataset
    name = ds_cfg.name.lower()

    if name == "breizhcrop":
        # Classification: splits handled via split arg
        logger.debug("Building BreizhCropDataset splits.")
        train_ds = BreizhCropDataset(
            level=ds_cfg.level,
            split="train",
            root=ds_cfg.root if ds_cfg.root is not None else None,
            preload_ram=ds_cfg.preload_ram,
        )

        val_ds = BreizhCropDataset(
            level=ds_cfg.level,
            split="val",
            root=ds_cfg.root if ds_cfg.root is not None else None,
            preload_ram=ds_cfg.preload_ram,
        )
        test_ds = BreizhCropDataset(
            level=ds_cfg.level,
            split="test",
            root=ds_cfg.root if ds_cfg.root is not None else None,
            preload_ram=ds_cfg.preload_ram,
        )

        normalizer = None
        if cfg.normalize:
            # Normalize over (T,F); cache stats in root directory if provided.
            cache_path = None
            if ds_cfg.root is not None:
                cache_path = str(Path(ds_cfg.root) / "breizhcrop_normalizer.npz")
            normalizer = fit_normalizer_from_dataset(
                train_ds,
                cache_path=cache_path,
            )
            train_ds = NormalizedDataset(train_ds, normalizer)
            val_ds = NormalizedDataset(val_ds, normalizer)
            test_ds = NormalizedDataset(test_ds, normalizer)

        seq_length_key = None

    elif name == "phenology":
        logger.debug("Building PhenologyTimeSeriesDataset from '{}'.", ds_cfg.meteo_npz_path)
        base_ds = PhenologyTimeSeriesDataset(
            PhenologyTimeSeriesConfig(
                meteo_npz_path=ds_cfg.meteo_npz_path,
                phenology_csv_path=ds_cfg.phenology_csv_path,
                target_column=ds_cfg.target_column,
                aggregate=ds_cfg.aggregate,
            )
        )
        cache_path = str(
            Path(ds_cfg.meteo_npz_path).parent / "phenology_normalizer.npz"
        )
        train_ds, val_ds, test_ds, normalizer = wrap_and_split_time_series_dataset(
            base_ds,
            ds_cfg.split,
            normalize=cfg.normalize,
            seq_length_key=None,
            cache_path=cache_path,
        )
        seq_length_key = None

    elif name == "yieldmapping":
        logger.debug("Building YieldMappingDataset from '{}'.", ds_cfg.npz_path)
        base_ds = YieldMappingDataset(
            YieldMappingConfig(
                npz_path=ds_cfg.npz_path,
                targets_csv_path=ds_cfg.targets_csv_path,
                target_column=ds_cfg.target_column,
            )
        )
        seq_length_key = "seq_length" if ds_cfg.use_seq_length else None
        cache_path = str(
            Path(ds_cfg.npz_path).parent / "yieldmapping_normalizer.npz"
        )
        train_ds, val_ds, test_ds, normalizer = wrap_and_split_time_series_dataset(
            base_ds,
            ds_cfg.split,
            normalize=cfg.normalize,
            seq_length_key=seq_length_key,
            cache_path=cache_path,
        )

    elif name == "cybench":
        # CYBench returns a dict of features; here we expose only a simple,
        # non-normalized view and rely on model-side adaptation if needed.
        logger.debug("Building CYBenchYieldDataset '{}'.", ds_cfg.dataset_name)
        base_ds = CYBenchYieldDataset(
            dataset_name=ds_cfg.dataset_name,
            root_dir=ds_cfg.root_dir,
            split=ds_cfg.split.train_split,
        )
        train_ds = base_ds
        val_ds = base_ds
        test_ds = base_ds
        normalizer = None
        seq_length_key = None

    elif name == "africa":
        # AfricaCropTypeMappingDataset is a spatial-temporal segmentation dataset
        # with dict inputs and label maps (H, W). It is not compatible with the
        # generic time-series (T, F) training loop used in train.py.
        raise ValueError(
            "Dataset 'africa' (AfricaCropTypeMappingDataset) is a segmentation "
            "dataset and is not yet supported by the generic train.py pipeline. "
            "Please use the example script 'example_usage/dataset_africa_crop_type_mapping.py' "
            "or implement a dedicated training loop for segmentation models."
        )

    else:
        raise ValueError(
            f"Unknown dataset.name='{ds_cfg.name}'. "
            "Supported: breizhcrop, phenology, yieldmapping, cybench, africa."
        )

    return train_ds, val_ds, test_ds, normalizer, seq_length_key


def build_dataloaders(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    cfg: DictConfig,
    seq_length_key: Optional[str],
):
    logger.debug(
        "Creating DataLoaders (batch_size={}, num_workers={})",
        cfg.batch_size,
        cfg.num_workers,
    )
    collate = lambda batch: collate_time_series_batch(batch, seq_length_key=seq_length_key)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate,
    )
    return train_loader, val_loader, test_loader


def build_module(cfg: DictConfig, dataset_example: Any, task_override: Optional[str] = None):
    """
    Build a TimeSeriesLightningModule for a given dataset + model config.
    """
    model_cfg = cfg.model
    task, num_classes = infer_task_and_num_classes(
        dataset_example, task_override or model_cfg.task
    )

    input_size = getattr(dataset_example, "num_features", None)
    if input_size is None:
        raise ValueError("Dataset must expose num_features for time-series models.")

    backbone = build_backbone(
        model_name=model_cfg.name,
        input_size=input_size,
        num_classes=num_classes,
        hidden_size=getattr(model_cfg, "hidden_size", 64),
        num_layers=getattr(model_cfg, "num_layers", 2),
        d_model=getattr(model_cfg, "d_model", 64),
        nhead=getattr(model_cfg, "nhead", 4),
        num_encoder_layers=getattr(model_cfg, "num_encoder_layers", 2),
    )
    module = TimeSeriesLightningModule(
        backbone=backbone,
        task=task,
        num_classes=num_classes,
        lr=model_cfg.lr,
        weight_decay=model_cfg.weight_decay,
    )
    return module


def build_backbone(
    model_name: str,
    input_size: int,
    num_classes: int,
    hidden_size: int = 64,
    num_layers: int = 2,
    d_model: int = 64,
    nhead: int = 4,
    num_encoder_layers: int = 2,
) -> torch.nn.Module:
    """
    Factory for LSTM / Transformer backbones based on a simple name.

    Args:
        model_name: "lstm" or "transformer"
        input_size: F
        num_classes: 1 for regression, >1 for classification
    """
    name = model_name.lower()
    if name == "lstm":
        return LSTMBaseline(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
        )
    if name == "transformer":
        return TransformerBaseline(
            input_size=input_size,
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_classes=num_classes,
        )
    raise ValueError(f"Unknown model_name='{model_name}'. Supported: 'lstm', 'transformer'.")


