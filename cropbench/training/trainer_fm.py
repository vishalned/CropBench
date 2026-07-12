from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from cropbench.training.lightning_utils import (
    TimeSeriesDataModule,
    FMLightningModule,
)
from pytorch_lightning.callbacks import RichProgressBar, ModelCheckpoint, EarlyStopping


torch.set_float32_matmul_precision('high')


def _build_feature_cache_path(cfg: DictConfig, split: str) -> Path:
    """
    Compute a deterministic cache file path for pre-extracted encoder features.

    Only the parts of the config that actually affect the encoder output are
    hashed (model + dataset + preprocessing). Trainer/seed changes do NOT
    invalidate the cache.

    The cache is anchored to the project root (get_original_cwd()), NOT the
    Hydra output directory, so all runs with the same config share one cache.

    Layout:
        <project_root>/feature_cache/<dataset_cls>/<model_cls>/<ckpt_experiment>/<split>_<hash8>.npz
    """
    from hydra.utils import get_original_cwd

    relevant: dict = {
        "model": OmegaConf.to_container(cfg.model, resolve=True),
        "dataset": OmegaConf.to_container(cfg.dataset, resolve=True),
    }
    if hasattr(cfg, "preprocessing") and cfg.preprocessing is not None:
        relevant["preprocessing"] = OmegaConf.to_container(cfg.preprocessing, resolve=True)

    cfg_hash = hashlib.md5(str(relevant).encode()).hexdigest()[:8]

    # Human-readable directory components
    dataset_cls = cfg.dataset._target_.split(".")[-1]          # e.g. CropHarvestDataset
    model_cls   = cfg.model._target_.split(".")[-1]            # e.g. CropFMBackbonePooled
    ckpt_path = cfg.model.get("pretrained_ckpt_path") or "no_ckpt"
    ckpt_exp = Path(ckpt_path).parent.parent.name              # e.g. base_pretrain_run_2

    project_root = Path(get_original_cwd())
    return project_root / "feature_cache" / dataset_cls / model_cls / ckpt_exp / f"{split}_{cfg_hash}.npz"

def train_fm(cfg: DictConfig) -> None:
    """
    Train a foundation-model style backbone.
    """
    pl.seed_everything(cfg.seed, workers=True)

    # # Data
    dm = TimeSeriesDataModule(cfg)
    dm.setup()

    # # Model backbone (e.g. CropFMBackbonePooled) from config
    backbone = instantiate(cfg.model, num_classes=dm.num_classes)

    pretrained_ckpt_path = cfg.model.get("pretrained_ckpt_path", None)
    if pretrained_ckpt_path:
        backbone.load_from_checkpoint(pretrained_ckpt_path)

    backbone.debug_backbone(
        pretrained_ckpt_path
    )  # debug the backbone ckpt loading. print shows up if logger is set to debug.

    # Lightning module wrapper
    task_type = str(cfg.task_type).lower()
    if task_type not in ("regression", "classification"):
        raise ValueError(f"Unsupported task_type: {task_type}")


    model = FMLightningModule(
        backbone=backbone,
        task_type=task_type,
        lr=cfg.trainer.lr,
        weight_decay=cfg.trainer.weight_decay,
        cfg=cfg,
    )

    callbacks = [RichProgressBar(leave=True)]

    if cfg.trainer.get("use_early_stopping", False):
        es = cfg.trainer.get("early_stopping", {})
        callbacks.append(EarlyStopping(
            monitor=es.get("monitor", "val_rmse"),
            patience=int(es.get("patience", 10)),
            mode=es.get("mode", "min"),
        ))

    use_ckpt = cfg.trainer.get("use_model_checkpoint", False)
    ckpt_callback = None
    if use_ckpt:
        mc = cfg.trainer.get("model_checkpoint", {})
        ckpt_callback = ModelCheckpoint(
            monitor=mc.get("monitor", "val_rmse"),
            mode=mc.get("mode", "min"),
            save_top_k=int(mc.get("save_top_k", 1)),
        )
        callbacks.append(ckpt_callback)


    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        num_sanity_val_steps=0,
        callbacks=callbacks,
    )

    sklearn_preds: torch.Tensor | None = None
    sklearn_targets: torch.Tensor | None = None

    if getattr(backbone, "finetune_method", "full") in ["rf", "xgboost"]:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # Tie the sklearn head's random_state to cfg.seed so that sweeping
        # `seed` in the config gives different RF models (different bootstrap
        # samples / feature subsets) while the split and features stay fixed.
        if hasattr(backbone, "_sklearn_head"):
            backbone._sklearn_head.set_params(random_state=cfg.seed)
        if cfg.get("cache_features", True):
            train_cache = _build_feature_cache_path(cfg, "train")
            val_cache = _build_feature_cache_path(cfg, "val")
            test_cache  = _build_feature_cache_path(cfg, "test")
        else:
            train_cache = None
            val_cache = None
            test_cache = None
        backbone.fit_features(dm, device=device, cache_path=train_cache)

        preds, ys, probs = backbone.predict_features(
            dm.test_dataloader(), device=device, cache_path=test_cache
        )
        sklearn_preds = preds
        sklearn_targets = ys
        
        val_preds, val_ys, val_probs = None, None, None
        if cfg.get("eval_on_val", True):
            val_preds, val_ys, val_probs = backbone.predict_features(
                dm.val_dataloader(), device=device, cache_path=val_cache
            )

        from cropbench.training.lightning_utils import _get_metrics_from_cfg
        
        # Calculate test metrics
        metrics_col = _get_metrics_from_cfg(cfg, num_classes=dm.num_classes).to("cpu")
        if task_type == "regression":
            preds_f = preds.float()
            ys_f = ys.float()
            if preds_f.dim() > 1 and preds_f.size(-1) == 1:
                preds_f = preds_f.squeeze(-1)
            if ys_f.dim() > 1 and ys_f.size(-1) == 1:
                ys_f = ys_f.squeeze(-1)
            metrics_col.update(preds_f, ys_f)
            test_results_raw = metrics_col.compute()
        else:
            test_results_raw = {}
            for m_name, m_obj in metrics_col.items():
                if m_name in ["AUROC", "top3_accuracy"]:
                    if probs is not None:
                        m_obj.update(probs.float(), ys.long())
                        test_results_raw[m_name] = m_obj.compute()
                else:
                    m_obj.update(preds.long(), ys.long())
                    test_results_raw[m_name] = m_obj.compute()
        
        # Calculate val metrics
        val_results_raw = {}
        if cfg.get("eval_on_val", True) and val_preds is not None:
            metrics_col.reset()
            if task_type == "regression":
                val_preds_f = val_preds.float()
                val_ys_f = val_ys.float()
                if val_preds_f.dim() > 1 and val_preds_f.size(-1) == 1:
                    val_preds_f = val_preds_f.squeeze(-1)
                if val_ys_f.dim() > 1 and val_ys_f.size(-1) == 1:
                    val_ys_f = val_ys_f.squeeze(-1)
                metrics_col.update(val_preds_f, val_ys_f)
                val_results_raw = metrics_col.compute()
            else:
                for m_name, m_obj in metrics_col.items():
                    if m_name in ["AUROC", "top3_accuracy"]:
                        if val_probs is not None:
                            m_obj.update(val_probs.float(), val_ys.long())
                            val_results_raw[m_name] = m_obj.compute()
                    else:
                        m_obj.update(val_preds.long(), val_ys.long())
                        val_results_raw[m_name] = m_obj.compute()

        combined_results = {f"test_{k}": v for k, v in test_results_raw.items()}
        combined_results.update({f"val_{k}": v for k, v in val_results_raw.items()})
        test_results = [combined_results]
    else:
        trainer.fit(model, datamodule=dm, ckpt_path=cfg.trainer.get("resume_ckpt_path"))
        best_ckpt = "best" if use_ckpt else None
        val_results_list = trainer.validate(model, datamodule=dm, ckpt_path=best_ckpt) if cfg.get("eval_on_val", True) else []
        test_results_list = trainer.test(model, datamodule=dm, ckpt_path=best_ckpt)
        combined_results = {}
        if test_results_list:
            combined_results.update(test_results_list[0])
        if val_results_list:
            combined_results.update(val_results_list[0])
        test_results = [combined_results] if combined_results else []

    # test_results is a list of dicts (one per dataloader); take the first.
    if test_results:
        flat_metrics = {
            k: float(v) if not isinstance(v, torch.Tensor) else (v.tolist() if v.numel() > 1 else float(v.item()))
            for k, v in test_results[0].items()
        }
        
        print("\n" + "-" * 32)
        print("Results:")
        print("-" * 32)
        for k, v in flat_metrics.items():
            print(f"{k}: {v}")
        print("-" * 32 + "\n")
        
        metrics_payload = {
            "seed": int(cfg.seed),
            "dataset_target": str(cfg.dataset._target_),
            "model_target": str(cfg.model._target_),
            "pretrained_ckpt_path": str(cfg.model.get("pretrained_ckpt_path", None)),
            "task_type": str(cfg.task_type),
            "trainer": "lightning_fm",
            "num_train_samples": len(dm.train_ds),
            "metrics": flat_metrics,
        }
        with open("metrics.json", "w") as f:
            json.dump(metrics_payload, f, indent=2)

    # Save raw predictions for walk-forward global metric aggregation.
    if sklearn_preds is not None:
        # sklearn (rf / xgboost) path — preds/targets already collected above
        with open("predictions.json", "w") as f:
            json.dump({"preds": sklearn_preds.tolist(), "targets": sklearn_targets.tolist()}, f)
    elif model._test_preds:
        # Lightning path
        preds_out = torch.cat(model._test_preds).tolist()
        targets_out = torch.cat(model._test_targets).tolist()
        with open("predictions.json", "w") as f:
            json.dump({"preds": preds_out, "targets": targets_out}, f)
