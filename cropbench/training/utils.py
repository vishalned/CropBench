from cropbench.transforms import (
    SpatialFlatteningDataset,
    TemporalAggregationDataset,
    NormalizedDataset,
    compute_dataset_stats,
    FeatureSelectionDataset
)
from pathlib import Path
from loguru import logger
from omegaconf import DictConfig
from torch.utils.data import Dataset, Subset
import sys
import torch
from typing import Any

def apply_preprocessing(ds: Dataset, cfg: DictConfig, split: str = "train") -> Dataset:
    """
    Apply preprocessing to a dataset.
    """
    spatial_cfg, temporal_cfg, normalize_cfg = (
        cfg.preprocessing.spatial,
        cfg.preprocessing.temporal,
        cfg.preprocessing.normalize,
    )
    if spatial_cfg.get("use_spatial_flatten"):
        logger.debug("Applying spatial flattening")
        ds = SpatialFlatteningDataset(ds)

    feature_selection_cfg = cfg.preprocessing.get("feature_selection")
    if feature_selection_cfg.get("use_feature_selection"):
        logger.debug(f"Applying feature selection: {dict(feature_selection_cfg)}")
        ds = FeatureSelectionDataset(ds, features_to_keep=dict(feature_selection_cfg.features_to_keep))

    if normalize_cfg.get("use_normalize"):
        logger.debug("Applying normalization (stats computed pre-aggregation)")
        if normalize_cfg.get("normalize_stats_path") is None:
            normalize_cfg.normalize_stats_path = (
                Path(cfg.dataset.root_dir) / "train_normalizer_stats.json"
            )
        # Only ever recompute stats on train split
        if split != "train":
            normalize_cfg.force_recompute = False
        compute_dataset_stats(
            ds,
            path=str(normalize_cfg.get("normalize_stats_path")),
            force_recompute=normalize_cfg.get("force_recompute"),
        )
        ds = NormalizedDataset(
            ds,
            stats_path=str(normalize_cfg.normalize_stats_path),
            scale_factor=normalize_cfg.get("scale_factor"),
        )

    if temporal_cfg.get("use_temporal_freq"):
        logger.debug("Applying temporal aggregation")
        ds = TemporalAggregationDataset(ds, freq=temporal_cfg.get("use_temporal_freq"))
    return ds


def subsample_split(ds: Dataset, cfg: DictConfig, split: str) -> Dataset:
    """
    Optionally subsample a split according to cfg.subsample.<split>.

    Supports:
      - Absolute integers (e.g. 50, 100)
      - Floats in (0, 1] representing percentages (e.g. 0.5 for 50%)

    If the requested subsample size is larger than the dataset size, the run exits early.
    """
    subsample_cfg = getattr(cfg, "subsample", None)
    if subsample_cfg is None:
        return ds

    max_samples = subsample_cfg.get(split, None)
    if max_samples is None:
        return ds

    n_total = len(ds)
    val = max_samples

    if isinstance(val, float):
        if 0.0 < val <= 1.0:
            max_samples = int(round(val * n_total))
            max_samples = max(1, max_samples)
        else:
            raise ValueError(
                f"Invalid subsample.{split} percentage: {val}. Expected a percentage between 0.0 and 1.0."
            )
    elif isinstance(val, int):
        max_samples = val
    else:
        raise ValueError(
            f"Invalid subsample.{split} type: {type(val)}. Expected int or float."
        )

    if max_samples <= 0:
        raise ValueError(
            f"Invalid subsample.{split}={max_samples}. Expected a positive number or percentage, but got {val}."
        )

    if max_samples > n_total:
        logger.info(
            f"Subsampling split '{split}': requested {max_samples} samples, but dataset only has {n_total}. Exiting early."
        )
        sys.exit(0)

    if max_samples == n_total:
        return ds

    # Deterministic split-wise subsampling controlled by cfg.seed.
    split_seed_offsets = {"train": 0, "val": 1, "test": 2}
    base_seed = int(getattr(cfg, "seed", 42))
    gen = torch.Generator()
    gen.manual_seed(base_seed + split_seed_offsets.get(split, 0))
    indices = torch.randperm(n_total, generator=gen)[:max_samples].tolist()
    logger.info(
        "Subsampling '{}' split: {} -> {} samples (cfg.subsample.{})",
        split,
        n_total,
        max_samples,
        split,
    )
    return Subset(ds, indices)



def resolve_dataset_attr(ds, attr: str, default: Any = None) -> Any:
    """
    Resolve attribute on a dataset, unwrapping Subsets and wrapper datasets.
    """
    cur = ds
    while cur is not None:
        if hasattr(cur, attr):
            return getattr(cur, attr)
        # Unwrap Subset or wrapper
        if isinstance(cur, Subset):
            cur = cur.dataset
        elif hasattr(cur, "_dataset"):
            cur = cur._dataset
        else:
            cur = None
    return default


