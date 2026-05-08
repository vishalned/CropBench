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
from torch.utils.data import Dataset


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
