"""
Naive baseline training script for CropBench.

Uses Hydra config (`configs/config.yaml`) and supports:
- Datasets: breizhcrop, phenology, yieldmapping (more can be added later).
- Models: random forest, XGBoost, phenology GDD / mean, yield linear trend.

Deep models (LSTM / Transformer) are handled by a separate Lightning-based script.
"""

from loguru import logger
import numpy as np
import torch
import json
from pytorch_lightning import seed_everything
from hydra.utils import instantiate
from omegaconf import DictConfig
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score
from cropbench.transforms import dataset_to_matrix, dataset_to_matrix_dataloader
from cropbench.training.utils import apply_preprocessing, subsample_split, resolve_dataset_attr
from cropbench.transforms import collect_sequences, collect_years_and_targets


def train_naive(cfg: DictConfig) -> None:
    """
    Train a naive baseline model.
    """
    seed_everything(cfg.seed, workers=True)
    splits = {}
    for s in ["train", "val", "test"]:
        from omegaconf import OmegaConf
        dataset_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
        dataset_cfg.pop("modality_roles", None) # pop modality roles since this doesnt exist in the dataset class
        ds = instantiate(dataset_cfg, split=s)
        ds = apply_preprocessing(ds, cfg, split=s)
        ds = subsample_split(ds, cfg, split=s)
        splits[s] = ds

    num_classes = resolve_dataset_attr(splits["train"], "num_classes", 1)
    model = instantiate(cfg.model, num_classes=num_classes)

    # Tie any sklearn model's random_state to cfg.seed so that sweeping seeds
    # gives reproducible but different model runs (different bootstrap samples,
    # feature subsets, etc.) without touching the fixed dataset split seed.
    if hasattr(model, "_clf") and hasattr(model._clf, "set_params"):
        model._clf.set_params(random_state=cfg.seed)
    elif hasattr(model, "set_params"):
        model.set_params(random_state=cfg.seed)

    if cfg.model_type == "matrix":
        logger.debug("Converting train and test sets to matrix format")
        X_train, y_train, _ = dataset_to_matrix(splits["train"], max_samples=None)
        X_test, y_test, _ = dataset_to_matrix(splits["test"], max_samples=None)

    elif cfg.model_type == "sequence":
        # For GDD or other classic sequence baselines that consume (T, F) arrays
        logger.debug("Collecting sequences from train and test sets for sequence model")
        X_train, y_train = collect_sequences(splits["train"])
        X_test, y_test = collect_sequences(splits["test"])
    elif cfg.model_type == "year_trend":
        # For linear trend baselines that use only year/harvest_year and targets
        year_key = getattr(cfg.model, "year_key", "year")
        logger.debug(
            "Collecting years (key='{}') and targets for year-trend model", year_key
        )
        X_train, y_train = collect_years_and_targets(splits["train"], year_key=year_key)
        X_test, y_test = collect_years_and_targets(splits["test"], year_key=year_key)
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}")

    # 4. Standard Fit/Predict
    model.fit(X_train, y_train)

    # 5. Global evaluation via TorchMetrics (single full-test update + compute)
    is_regression = str(cfg.task_type).lower() == "regression"
    
    # helper to load metrics from cfg if available
    def _get_metrics_from_cfg(cfg: DictConfig, num_classes: int = 1) -> MetricCollection:
        if not hasattr(cfg, "metrics") or cfg.metrics is None:
            raise ValueError("cfg.metrics is not defined. Please provide metrics in your config.")
        metrics_dict = {}
        from functools import partial
        for name, metric_cfg in cfg.metrics.items():
            # Skip metrics that require probabilities (soft labels)
            if name in ["AUROC"]:
                continue
            
            metric = instantiate(metric_cfg)
            if isinstance(metric, partial):
                try:
                    metric = metric(num_classes=num_classes)
                except TypeError:
                    metric = metric()
            metrics_dict[name] = metric
        return MetricCollection(metrics_dict)

    if is_regression:
        preds = model.predict(X_test)
        y_pred_t = torch.from_numpy(np.asarray(preds, dtype=np.float32))
        y_true_t = torch.from_numpy(np.asarray(y_test, dtype=np.float32))
        metric_collection = _get_metrics_from_cfg(cfg)
        metric_collection.update(y_pred_t, y_true_t)
        results = metric_collection.compute()
    else:
        y_true_t = torch.from_numpy(np.asarray(y_test, dtype=np.int64))
        num_classes = int(resolve_dataset_attr(splits["train"], "num_classes", 1))

        # Always compute top-1 from hard class predictions (matches old behavior).
        preds = model.predict(X_test)
        y_pred_labels_t = torch.from_numpy(np.asarray(preds, dtype=np.int64))
        metric_collection = _get_metrics_from_cfg(cfg, num_classes=num_classes)
        metric_collection.update(y_pred_labels_t, y_true_t)
        results = metric_collection.compute()

        # Try computing score-based metrics (e.g. AUROC, Top3) if predict_proba is available
        score_arr = None
        if hasattr(model, "_clf") and hasattr(model._clf, "predict_proba"):
            score_arr = model._clf.predict_proba(X_test)
        elif hasattr(model, "predict_proba"):
            score_arr = model.predict_proba(X_test)

        if score_arr is not None:
            y_score_t = torch.from_numpy(np.asarray(score_arr, dtype=np.float32))
            if y_score_t.ndim == 2 and y_score_t.shape[1] == num_classes:
                # AUROC requires soft probability labels, so we evaluate it separately here
                if "AUROC" in cfg.metrics:
                    from functools import partial
                    metric_cfg = cfg.metrics["AUROC"]
                    auroc_metric = instantiate(metric_cfg)
                    if isinstance(auroc_metric, partial):
                        auroc_metric = auroc_metric(num_classes=num_classes)
                    
                    auroc_metric.update(y_score_t, y_true_t)
                    results["AUROC"] = auroc_metric.compute()
            else:
                logger.warning(
                    "predict_proba shape {} does not match num_classes {}",
                    tuple(y_score_t.shape),
                    num_classes,
                )


    print("--------------------------------")
    print("Results:")
    print("--------------------------------")
    for name, value in results.items():
        print(f"{name}: {value}")
    print("--------------------------------")

    # Save metrics to JSON (one file per Hydra run directory)
    metrics_payload = {
        "seed": int(cfg.seed),
        "dataset_target": str(cfg.dataset._target_),
        "model_target": str(cfg.model._target_),
        "task_type": str(cfg.task_type),
        "model_type": str(cfg.model_type),
        "trainer": "naive",
        "num_train_samples": len(splits["train"]),
        "metrics": {k: v.tolist() if v.numel() > 1 else float(v.item()) for k, v in results.items()},
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)
