"""
Naive (non-Lightning) training script for RandomForest baselines with Hydra.

This script reuses the same dataset configs as the Lightning pipeline but
trains an sklearn-based RandomForestBaseline on flattened time-series inputs.

Usage examples (from repo root):

    # BreizhCrop classification
    python train_naive.py dataset=breizhcrop model=rf model.task=classification

    # Phenology regression
    python train_naive.py dataset=phenology model=rf

    # YieldMapping regression
    python train_naive.py dataset=yieldmapping model=rf
"""

from __future__ import annotations

from typing import Any, Tuple

from loguru import logger
import numpy as np
import torch

import hydra
from omegaconf import DictConfig, OmegaConf

from cropbench.training import build_datasets
from cropbench.models import RandomForestBaseline
from cropbench.datasets import AfricaCropTypeMappingDataset


def _dataset_to_matrix(dataset: Any) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a (x:(T,F), y, extras) dataset into numpy arrays:
        X: (N, T, F)
        y: (N,)
    """
    xs = []
    ys = []
    for i in range(len(dataset)):
        x, y, extras = dataset[i]
        # x may be torch.Tensor or np.ndarray
        if hasattr(x, "detach"):
            x_np = x.detach().cpu().numpy()
        else:
            x_np = np.asarray(x)
        xs.append(x_np)

        # y may be torch.Tensor or scalar/np
        if hasattr(y, "detach"):
            y_np = y.detach().cpu().numpy()
            if np.isscalar(y_np):
                ys.append(float(y_np))
            else:
                ys.append(float(np.asarray(y_np).ravel()[0]))
        else:
            ys.append(float(np.asarray(y).ravel()[0]))

    X = np.stack(xs, axis=0)  # (N, T, F)
    y = np.asarray(ys)
    return X, y


def _infer_task_and_num_classes(dataset: Any, model_task: str) -> Tuple[str, int]:
    task = model_task.lower()
    if task not in {"regression", "classification"}:
        raise ValueError(f"Unknown task='{model_task}'. Use 'regression' or 'classification'.")

    num_classes = getattr(dataset, "num_classes", 1)
    if task == "regression":
        num_classes = 1
    return task, num_classes


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    # Configure loguru level from Hydra config (log_level: INFO / DEBUG / ...).
    from sys import stdout

    logger.remove()
    logger.add(stdout, level=str(cfg.log_level))

    logger.debug("Starting naive RF training entrypoint.")
    logger.debug("Full config:\n{}", OmegaConf.to_yaml(cfg))

    model_cfg = cfg.model
    if model_cfg.name.lower() != "rf":
        raise ValueError(
            f"train_naive.py supports only model.name='rf', got '{model_cfg.name}'. "
            "Use train.py for LSTM/Transformer baselines."
        )

    # Decide adapter based on dataset task kind.
    task_kind = str(getattr(cfg.dataset, "task_kind", "timeseries")).lower()
    if task_kind == "segmentation":
        # Special handling for segmentation-style datasets (currently Africa).
        _run_africa_rf(cfg)
        return

    # Default path: time-series datasets built via builders (BreizhCrop, Phenology, etc.)
    logger.debug("Building datasets (name='{}')", cfg.dataset.name)
    train_ds, val_ds, test_ds, normalizer, seq_length_key = build_datasets(cfg)
    logger.debug(
        "Datasets built: train={} samples, val={}, test={}",
        len(train_ds),
        len(val_ds),
        len(test_ds),
    )

    # Determine task and num_classes from dataset + config
    task, num_classes = _infer_task_and_num_classes(train_ds, cfg.model.task)
    logger.debug("Inferred task='{}', num_classes={}", task, num_classes)

    # Materialize train/val/test into numpy matrices
    logger.debug("Converting train dataset to numpy matrix.")
    X_train, y_train = _dataset_to_matrix(train_ds)
    logger.debug("Train matrix shape: X={}, y={}", X_train.shape, y_train.shape)

    logger.debug("Converting val dataset to numpy matrix.")
    X_val, y_val = _dataset_to_matrix(val_ds)
    logger.debug("Val matrix shape: X={}, y={}", X_val.shape, y_val.shape)

    logger.debug("Converting test dataset to numpy matrix.")
    X_test, y_test = _dataset_to_matrix(test_ds)
    logger.debug("Test matrix shape: X={}, y={}", X_test.shape, y_test.shape)

    # Build RandomForest baseline

    rf = RandomForestBaseline(
        num_classes=num_classes,
        n_estimators=model_cfg.n_estimators,
        max_depth=model_cfg.max_depth,
        random_state=model_cfg.random_state,
    )

    logger.info("Fitting RandomForestBaseline on train set (N={}, T={}, F={}).", *X_train.shape)
    rf.fit(X_train, y_train)

    # Evaluate
    logger.info("Evaluating RandomForestBaseline on validation and test sets.")
    y_val_pred = rf.predict(X_val)
    y_test_pred = rf.predict(X_test)

    if task == "regression":
        from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

        val_mse = mean_squared_error(y_val, y_val_pred)
        val_rmse = float(np.sqrt(val_mse))
        val_mae = mean_absolute_error(y_val, y_val_pred)
        val_r2 = r2_score(y_val, y_val_pred)

        test_mse = mean_squared_error(y_test, y_test_pred)
        test_rmse = float(np.sqrt(test_mse))
        test_mae = mean_absolute_error(y_test, y_test_pred)
        test_r2 = r2_score(y_test, y_test_pred)

        logger.info(
            "Validation (regression): MSE={:.4f}, RMSE={:.4f}, MAE={:.4f}, R2={:.4f}",
            val_mse,
            val_rmse,
            val_mae,
            val_r2,
        )
        logger.info(
            "Test (regression):       MSE={:.4f}, RMSE={:.4f}, MAE={:.4f}, R2={:.4f}",
            test_mse,
            test_rmse,
            test_mae,
            test_r2,
        )
    else:
        from sklearn.metrics import accuracy_score

        # For classification, y are class indices
        y_val_int = y_val.astype(int)
        y_test_int = y_test.astype(int)
        val_acc = accuracy_score(y_val_int, y_val_pred)
        test_acc = accuracy_score(y_test_int, y_test_pred)

        logger.info("Validation (classification): accuracy={:.4f}", val_acc)
        logger.info("Test (classification):       accuracy={:.4f}", test_acc)


def _extract_pixel_features_from_sample(
    x_dict: dict,
    y_map: torch.Tensor,
    modalities: Tuple[str, ...],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Given a single Africa sample:
        x_dict: {'s1', 's2', 'planet'} each (C, H, W, T)
        y_map: (H, W)

    Return:
        X_pix: (N_pix, F)   features per pixel (time-averaged per band)
        y_pix: (N_pix,)     class labels per pixel
    """
    feats = []
    for key in modalities:
        grid = x_dict[key]  # (C, H, W, T)
        grid_mean = grid.mean(dim=-1)  # (C, H, W)
        C, H, W = grid_mean.shape
        grid_flat = grid_mean.reshape(C, -1).permute(1, 0).contiguous()  # (H*W, C)
        feats.append(grid_flat)

    X_pix = torch.cat(feats, dim=1)  # (H*W, F_total)
    y_pix = y_map.reshape(-1).contiguous()  # (H*W,)
    return X_pix, y_pix


def _collect_pixels_from_dataset(
    dataset: AfricaCropTypeMappingDataset,
    max_pixels: int | None = None,
    modalities: Tuple[str, ...] = ("s1", "s2", "planet"),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loop over an AfricaCropTypeMappingDataset and collect per-pixel features + labels.

    Optionally stop once `max_pixels` total pixels have been collected (for speed).
    """
    X_list = []
    y_list = []
    total_pixels = 0

    for idx in range(len(dataset)):
        x, y, extras = dataset[idx]
        X_pix, y_pix = _extract_pixel_features_from_sample(x, y, modalities=modalities)

        X_list.append(X_pix)
        y_list.append(y_pix)
        total_pixels += X_pix.shape[0]

        if max_pixels is not None and total_pixels >= max_pixels:
            logger.debug(
                "Reached max_pixels={} after {} samples (current total_pixels={}).",
                max_pixels,
                idx + 1,
                total_pixels,
            )
            break

    X = torch.cat(X_list, dim=0)
    y = torch.cat(y_list, dim=0)

    if max_pixels is not None and X.shape[0] > max_pixels:
        X = X[:max_pixels]
        y = y[:max_pixels]

    X_np = X.cpu().numpy().astype(np.float32)
    y_np = y.cpu().numpy().astype(int)
    return X_np, y_np


def _run_africa_rf(cfg: DictConfig) -> None:
    """
    Specialized RF baseline for AfricaCropTypeMappingDataset (per-pixel classification).
    """
    ds_cfg = cfg.dataset
    logger.debug("Running Africa RF segmentation baseline via train_naive.py.")

    logger.info(
        "Loading AfricaCropTypeMappingDataset (root_dir='{}', country='{}').",
        ds_cfg.root_dir,
        ds_cfg.country,
    )
    train_ds = AfricaCropTypeMappingDataset(
        root_dir=ds_cfg.root_dir,
        country=ds_cfg.country,
        split="train",
        resize_planet=ds_cfg.resize_planet,
        calculate_bands=ds_cfg.calculate_bands,
        normalize=ds_cfg.normalize,
    )
    val_ds = AfricaCropTypeMappingDataset(
        root_dir=ds_cfg.root_dir,
        country=ds_cfg.country,
        split="val",
        resize_planet=ds_cfg.resize_planet,
        calculate_bands=ds_cfg.calculate_bands,
        normalize=ds_cfg.normalize,
    )
    test_ds = AfricaCropTypeMappingDataset(
        root_dir=ds_cfg.root_dir,
        country=ds_cfg.country,
        split="test",
        resize_planet=ds_cfg.resize_planet,
        calculate_bands=ds_cfg.calculate_bands,
        normalize=ds_cfg.normalize,
    )

    logger.info(
        "Africa tiles: train={}, val={}, test={}",
        len(train_ds),
        len(val_ds),
        len(test_ds),
    )

    # Modalities to use (e.g., ["s2"] to ignore S1 and Planet)
    raw_modalities = getattr(ds_cfg, "modalities", ["s1", "s2", "planet"])
    modalities = tuple(str(m).lower() for m in raw_modalities)
    logger.info("Using modalities for Africa RF baseline: {}", modalities)

    # Collect per-pixel training data (possibly subsampled)
    max_train_pixels = getattr(ds_cfg, "max_train_pixels", None)
    if max_train_pixels is not None:
        logger.info(
            "Collecting up to {} training pixels for Africa RF baseline.",
            max_train_pixels,
        )
    else:
        logger.info(
            "Collecting all training pixels for Africa RF baseline (may be large)."
        )

    X_train_pix, y_train_pix = _collect_pixels_from_dataset(
        train_ds,
        max_pixels=max_train_pixels,
        modalities=modalities,
    )
    logger.info(
        "Collected training pixels: N={}, F={} (per pixel).",
        X_train_pix.shape[0],
        X_train_pix.shape[1],
    )

    # Validation / test pixels
    logger.info("Collecting validation pixels.")
    X_val_pix, y_val_pix = _collect_pixels_from_dataset(
        val_ds,
        max_pixels=None,
        modalities=modalities,
    )
    logger.info(
        "Validation pixels: N={}, F={}.",
        X_val_pix.shape[0],
        X_val_pix.shape[1],
    )

    logger.info("Collecting test pixels.")
    X_test_pix, y_test_pix = _collect_pixels_from_dataset(
        test_ds,
        max_pixels=None,
        modalities=modalities,
    )
    logger.info(
        "Test pixels: N={}, F={}.",
        X_test_pix.shape[0],
        X_test_pix.shape[1],
    )

    # RF baseline expects (N, T, F); treat each pixel as sequence length 1
    X_train = X_train_pix[:, None, :]  # (N, 1, F)
    X_val = X_val_pix[:, None, :]
    X_test = X_test_pix[:, None, :]

    # Task is classification; num_classes from dataset
    num_classes = train_ds.num_classes
    model_cfg = cfg.model

    rf = RandomForestBaseline(
        num_classes=num_classes,
        n_estimators=model_cfg.n_estimators,
        max_depth=model_cfg.max_depth,
        random_state=model_cfg.random_state,
    )

    logger.info(
        "Fitting Africa RandomForestBaseline on training pixels: N={}, T=1, F={}.",
        X_train.shape[0],
        X_train.shape[2],
    )
    rf.fit(X_train, y_train_pix)

    from sklearn.metrics import accuracy_score

    logger.info("Evaluating Africa RF baseline on validation pixels.")
    y_val_pred = rf.predict(X_val)
    val_acc = accuracy_score(y_val_pix, y_val_pred)
    logger.info("Validation pixel accuracy: {:.4f}", val_acc)

    logger.info("Evaluating Africa RF baseline on test pixels.")
    y_test_pred = rf.predict(X_test)
    test_acc = accuracy_score(y_test_pix, y_test_pred)
    logger.info("Test pixel accuracy: {:.4f}", test_acc)


if __name__ == "__main__":
    main()

