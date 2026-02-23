"""
Naive baseline training script for CropBench.

Uses Hydra config (`configs/config.yaml`) and supports:
- Datasets: breizhcrop, phenology, yieldmapping (more can be added later).
- Models: random forest, XGBoost, phenology GDD, yield linear trend.

Deep models (LSTM / Transformer) are handled by a separate Lightning-based script.
"""

import torch

import numpy as np
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from cropbench.transforms import SpatialFlatteningDataset, TemporalAggregationDataset, NormalizedDataset, compute_dataset_stats
from cropbench.transforms import dataset_to_matrix
from cropbench.training.metrics import get_default_metrics


def build_dataset(cfg: DictConfig, split: str):
    # This replaces the entire if/else block
    return instantiate(cfg.dataset, split=split)

def collect_sequences(ds):
    """Helper for non-matrix models like GDD or Linear Trend."""
    X_list, y_list = [], []
    for x, y, _ in ds:
        # Convert (C, T) -> (T, C) if the baseline expects time-first
        X_list.append(x.numpy().T if isinstance(x, torch.Tensor) else x.T)
        y_list.append(y.item() if isinstance(y, torch.Tensor) else y)
    return X_list, np.array(y_list)


def apply_preprocessing(ds, cfg):
    pp = cfg.preprocessing
    if pp.get("spatial_flatten"):
        ds = SpatialFlatteningDataset(ds)
    if pp.get("temporal_freq"):
        ds = TemporalAggregationDataset(ds, freq=pp.temporal_freq)
    if cfg.get("normalize"):
        # Logic to get/compute stats
        compute_dataset_stats(ds, stats_path=pp.normalize_stats_path)
        ds = NormalizedDataset(ds, stats_path=pp.normalize_stats_path)
    return ds

@hydra.main(config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:

    splits = {}
    for s in ["train", "val", "test"]:
        ds = instantiate(cfg.dataset, split=s)
        ds = apply_preprocessing(ds, cfg)
        splits[s] = ds

    model = instantiate(cfg.model)

    if cfg.model_type == "matrix":
        X_train, y_train, _ = dataset_to_matrix(splits["train"])
        X_test, y_test, _ = dataset_to_matrix(splits["test"])
    else:
        # For GDD/Trend: Custom extraction logic
        X_train, y_train = collect_sequences(splits["train"])
        X_test, y_test = collect_sequences(splits["test"])

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    # 5. Standard Evaluation
    metrics = get_default_metrics(cfg.task_type) # regression or classification
    results = {name: fn(preds, y_test) for name, fn in metrics.items()}
    print(results)



if __name__ == "__main__":
    main()

