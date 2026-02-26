"""
Naive baseline training script for CropBench.

Uses Hydra config (`configs/config.yaml`) and supports:
- Datasets: breizhcrop, phenology, yieldmapping (more can be added later).
- Models: random forest, XGBoost, phenology GDD, yield linear trend.

Deep models (LSTM / Transformer) are handled by a separate Lightning-based script.
"""

import torch
from loguru import logger
import numpy as np
from pathlib import Path
from sys import stdout
import json
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from cropbench.transforms import SpatialFlatteningDataset, TemporalAggregationDataset, NormalizedDataset, compute_dataset_stats
from cropbench.transforms import dataset_to_matrix
from cropbench.training.metrics import get_default_metrics


def collect_sequences(ds):
    """Helper for sequence models like GDD that operate on (T, F) arrays."""
    X_list, y_list = [], []
    for x, y, _ in ds:
        # Convert (C, T) -> (T, C) if the baseline expects time-first
        X_list.append(x.numpy().T if isinstance(x, torch.Tensor) else x.T)
        y_list.append(y.item() if isinstance(y, torch.Tensor) else y)
    return X_list, np.array(y_list)


def collect_years_and_targets(ds, year_key: str = "year"):
    """
    Helper for year-trend baselines that fit y ≈ a + b * year.

    Extracts a 1D array of years from extras[year_key] and a 1D array of targets.
    """
    years, targets = [], []
    for _, y, extras in ds:
        if year_key not in extras:
            raise KeyError(f"extras does not contain required key '{year_key}'")
        years.append(extras[year_key])
        targets.append(y.item() if isinstance(y, torch.Tensor) else y)
    return np.asarray(years, dtype=np.float64), np.asarray(targets, dtype=np.float64)


def apply_preprocessing(ds, cfg):
    spatial_cfg, temporal_cfg, normalize_cfg = cfg.preprocessing.spatial, cfg.preprocessing.temporal, cfg.preprocessing.normalize
    if spatial_cfg.get("use_spatial_flatten"):
        logger.debug("Applying spatial flattening")
        ds = SpatialFlatteningDataset(ds)
    if temporal_cfg.get("use_temporal_freq"):
        logger.debug("Applying temporal aggregation")
        ds = TemporalAggregationDataset(ds, freq=temporal_cfg.get("use_temporal_freq"))
    if normalize_cfg.get("use_normalize"):
        logger.debug("Applying normalization")
        # Logic to get/compute stats
        # if the stats_path is not set, use the root of the dataset
        if normalize_cfg.get("normalize_stats_path") is None:
            normalize_cfg.normalize_stats_path = Path(cfg.dataset.root_dir) / "train_normalizer_stats.json"
        compute_dataset_stats(ds, path=str(normalize_cfg.get("normalize_stats_path")), force_recompute=normalize_cfg.get("force_recompute"))
        ds = NormalizedDataset(ds, stats_path=str(normalize_cfg.normalize_stats_path))
    return ds

@hydra.main(config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:

    print(OmegaConf.to_yaml(cfg))
    # remove any existing log handlers
    logger.remove()
    logger.add(stdout, level=str(cfg.log_level))

    logger.debug("Starting naive baseline training entrypoint.")
    logger.debug("Full config:\n{}", OmegaConf.to_yaml(cfg))


    splits = {}
    for s in ["train", "val", "test"]:
        ds = instantiate(cfg.dataset, split=s)
        ds = apply_preprocessing(ds, cfg)
        splits[s] = ds

    model = instantiate(cfg.model, num_classes=ds.num_classes)

    if cfg.model_type == "matrix":
        logger.debug("Converting train and test sets to matrix format")
        X_train, y_train, _ = dataset_to_matrix(splits["train"])
        X_test, y_test, _ = dataset_to_matrix(splits["test"])
    elif cfg.model_type == "sequence":
        # For GDD or other classic sequence baselines that consume (T, F) arrays
        logger.debug("Collecting sequences from train and test sets for sequence model")
        X_train, y_train = collect_sequences(splits["train"])
        X_test, y_test = collect_sequences(splits["test"])
    elif cfg.model_type == "year_trend":
        # For linear trend baselines that use only year/harvest_year and targets
        year_key = getattr(cfg.model, "year_key", "year")
        logger.debug("Collecting years (key='{}') and targets for year-trend model", year_key)
        X_train, y_train = collect_years_and_targets(splits["train"], year_key=year_key)
        X_test, y_test = collect_years_and_targets(splits["test"], year_key=year_key)
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}")

    # 4. Standard Fit/Predict
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    # 5. Standard Evaluation (convert to torch for shared metrics)
    is_regression = str(cfg.task_type).lower() == "regression"
    if is_regression:
        y_pred_t = torch.from_numpy(np.asarray(preds, dtype=np.float32))
        y_true_t = torch.from_numpy(np.asarray(y_test, dtype=np.float32))
    else:
        y_pred_t = torch.from_numpy(np.asarray(preds, dtype=np.int64))
        y_true_t = torch.from_numpy(np.asarray(y_test, dtype=np.int64))

    metrics = get_default_metrics(cfg.task_type)  # regression or classification
    results = {name: fn(y_pred_t, y_true_t) for name, fn in metrics.items()}

    print("--------------------------------")
    print("Results:")
    print("--------------------------------")
    for name, value in results.items():
        print(f"{name}: {value}")
    print("--------------------------------")

    # Save metrics to JSON (one file per Hydra run directory)
    metrics_payload = {
        "dataset_target": str(cfg.dataset._target_),
        "model_target": str(cfg.model._target_),
        "task_type": str(cfg.task_type),
        "model_type": str(cfg.model_type),
        "metrics": {k: float(v.item()) for k, v in results.items()},
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)



if __name__ == "__main__":
    main()

