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
from cropbench.training.utils import apply_preprocessing
from cropbench.transforms import collect_sequences, collect_years_and_targets


def train_naive(cfg: DictConfig) -> None:
    """
    Train a naive baseline model.
    """
    seed_everything(cfg.seed, workers=True)
    splits = {}
    for s in ["train", "val", "test"]:
        ds = instantiate(cfg.dataset, split=s)
        ds = apply_preprocessing(ds, cfg, split=s)
        splits[s] = ds

    model = instantiate(cfg.model, num_classes=ds.num_classes)

    if cfg.model_type == "matrix":
        logger.debug("Converting train and test sets to matrix format")
        X_train, y_train, _ = dataset_to_matrix(splits["train"], max_samples=50000)
        X_test, y_test, _ = dataset_to_matrix(splits["test"], max_samples=50000)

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
    if is_regression:
        preds = model.predict(X_test)
        y_pred_t = torch.from_numpy(np.asarray(preds, dtype=np.float32))
        y_true_t = torch.from_numpy(np.asarray(y_test, dtype=np.float32))
        metric_collection = MetricCollection(
            {
                "mse": MeanSquaredError(squared=True),
                "rmse": MeanSquaredError(squared=False),
                "mae": MeanAbsoluteError(),
                "r2": R2Score(),
            }
        )
        metric_collection.update(y_pred_t, y_true_t)
    else:
        y_true_t = torch.from_numpy(np.asarray(y_test, dtype=np.int64))
        num_classes = int(getattr(splits["train"], "num_classes", 1))

        # Always compute top-1 from hard class predictions (matches old behavior).
        preds = model.predict(X_test)
        y_pred_labels_t = torch.from_numpy(np.asarray(preds, dtype=np.int64))
        metric_collection = MetricCollection(
            {"accuracy": MulticlassAccuracy(num_classes=num_classes, average="micro")}
        )
        metric_collection.update(y_pred_labels_t, y_true_t)
        results = metric_collection.compute()

        # Compute top-3 only when valid class-score outputs are available.
        score_arr = None
        if hasattr(model, "_clf") and hasattr(model._clf, "predict_proba"):
            score_arr = model._clf.predict_proba(X_test)
        elif hasattr(model, "predict_proba"):
            score_arr = model.predict_proba(X_test)

        if score_arr is not None:
            y_score_t = torch.from_numpy(np.asarray(score_arr, dtype=np.float32))
            if y_score_t.ndim == 2 and y_score_t.shape[1] == num_classes:
                top_k = max(1, min(3, num_classes))
                top3_metric = MulticlassAccuracy(
                    num_classes=num_classes, top_k=top_k, average="micro"
                )
                top3_metric.update(y_score_t, y_true_t)
                results["top3_accuracy"] = top3_metric.compute()
            else:
                logger.warning(
                    "Skipping top3_accuracy: predict_proba shape {} does not match num_classes {}",
                    tuple(y_score_t.shape),
                    num_classes,
                )

    if is_regression:
        results = metric_collection.compute()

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
        "metrics": {k: float(v.item()) for k, v in results.items()},
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)
