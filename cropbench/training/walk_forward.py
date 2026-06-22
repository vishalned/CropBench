import os
import json
import torch
import numpy as np
from loguru import logger
from omegaconf import OmegaConf, DictConfig
from hydra.utils import instantiate

# Import all sub-trainers
from .trainer_naive import train_naive
from .trainer_nn import train_nn
from .trainer_fm import train_fm

def train_walk_forward(cfg: DictConfig) -> None:
    """
    Meta-trainer wrapper for walk-forward validation.
    """
    model_mapping = {
        "naive": train_naive,
        "lightning_fm": train_fm,
        "lightning_nn": train_nn,
    }

    original_cwd = os.getcwd()

    wrapped_type = cfg.trainer.wrapped_trainer_type
    if wrapped_type not in model_mapping:
        raise ValueError(f"Unsupported wrapped trainer type: {wrapped_type}")

    wrapped_trainer = model_mapping[wrapped_type]

    # 1. Instantiate the dataset once to inspect all available years
    dataset_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    dataset_cfg.pop("modality_roles", None)
    base_ds = instantiate(dataset_cfg, split="train")
    
    # Extract unique years
    all_years = base_ds.all_years

    # Determine test years to run
    start_year = cfg.trainer.get("start_year", all_years[-5])
    end_year = cfg.trainer.get("end_year", all_years[-1])
    test_years = [y for y in all_years if start_year <= y <= end_year]

    logger.info(f"Running walk-forward evaluation on years: {test_years}")

    fold_metrics = {}

    # 2. Walk-Forward Loop
    for test_yr in test_years:
        logger.info(f"====== Walk-Forward Fold: Test Year {test_yr} ======")

        tr_years = [y for y in all_years if y < test_yr]
        val_years = [test_yr - 1] if (test_yr - 1) in tr_years else tr_years[-1:]
        te_years = [test_yr]

        # Override dataset configs
        fold_cfg = cfg.copy()
        fold_cfg.dataset.train_years = tr_years
        fold_cfg.dataset.val_years = val_years
        fold_cfg.dataset.test_years = te_years

        # Set trainer type back to the wrapped trainer type so it runs normally
        fold_cfg.trainer.type = wrapped_type

        # Merge with wrapped trainer defaults to ensure all required fields (e.g. accelerator, devices) exist
        from hydra.utils import get_original_cwd
        config_dir = os.path.join(get_original_cwd(), "configs", "trainer")
        
        wrapped_yaml_path = os.path.join(config_dir, f"{wrapped_type}.yaml")
        if os.path.exists(wrapped_yaml_path):
            wrapped_trainer_cfg = OmegaConf.load(wrapped_yaml_path)
            fold_cfg.trainer = OmegaConf.merge(wrapped_trainer_cfg, fold_cfg.trainer)

        # Create a dedicated directory for this fold
        fold_dir = os.path.join(original_cwd, f"fold_{test_yr}")
        os.makedirs(fold_dir, exist_ok=True)

        # Temporarily change working directory so sub-trainer output goes to fold_dir
        os.chdir(fold_dir)

        try:
            wrapped_trainer(fold_cfg)

            # Read back metrics.json
            metrics_path = os.path.join(fold_dir, "metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path) as f:
                    fold_metrics[test_yr] = json.load(f)["metrics"]
            else:
                logger.warning(f"No metrics.json found for fold {test_yr}")
        finally:
            os.chdir(original_cwd)

    # 3. Aggregate metrics
    if not fold_metrics:
        logger.error("No fold metrics were collected!")
        return

    aggregated_metrics = {}
    first_fold = list(fold_metrics.keys())[0]
    metric_names = list(fold_metrics[first_fold].keys())

    for m in metric_names:
        values = []
        for yr in test_years:
            if yr in fold_metrics and m in fold_metrics[yr]:
                val = fold_metrics[yr][m]
                if isinstance(val, (int, float)):
                    values.append(val)
        if values:
            aggregated_metrics[f"mean_{m}"] = float(np.mean(values))
            aggregated_metrics[f"std_{m}"] = float(np.std(values))

    logger.info("Walk-Forward aggregated metrics: {}", aggregated_metrics)

    # 5. Save master metrics.json in the root run folder
    master_payload = {
        "seed": int(cfg.seed),
        "dataset_target": str(cfg.dataset._target_),
        "model_target": str(cfg.model._target_),
        "task_type": str(cfg.task_type),
        "trainer": f"walk_forward_{wrapped_type}",
        "folds": {str(yr): m for yr, m in fold_metrics.items()},
        "metrics": aggregated_metrics,
    }
    with open("metrics.json", "w") as f:
        json.dump(master_payload, f, indent=2)
