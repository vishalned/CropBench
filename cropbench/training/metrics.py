"""
Task-aware metrics for CropBench, scoped to training.

Defines a small set of metrics for the two main task types:

- Regression: scalar targets (e.g. yield, phenology DOY)
- Classification: discrete labels (e.g. crop type)

All metrics operate on torch tensors.
"""

from __future__ import annotations

from typing import Callable, Dict, Literal

import torch

TaskType = Literal["regression", "classification"]


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------


def regression_mse(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Mean squared error."""
    y_pred = y_pred.float()
    y_true = y_true.float()
    return torch.mean((y_pred - y_true) ** 2)


def regression_rmse(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Root mean squared error."""
    return torch.sqrt(regression_mse(y_pred, y_true))


def regression_mae(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Mean absolute error."""
    y_pred = y_pred.float()
    y_true = y_true.float()
    return torch.mean(torch.abs(y_pred - y_true))


def regression_r2(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Coefficient of determination R^2."""
    y_pred = y_pred.float()
    y_true = y_true.float()
    y_mean = torch.mean(y_true)
    ss_res = torch.sum((y_true - y_pred) ** 2)
    ss_tot = torch.sum((y_true - y_mean) ** 2)
    if ss_tot <= 0:
        # Degenerate case: zero variance in targets
        return torch.tensor(0.0, device=y_true.device, dtype=y_true.dtype)
    return 1.0 - ss_res / ss_tot


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------


def classification_accuracy(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    from_logits: bool = True,
) -> torch.Tensor:
    """
    Standard top-1 accuracy.

    Args:
        outputs: (B, num_classes) logits or probabilities, or (B,) predicted labels.
        targets: (B,) integer labels.
        from_logits: If True, `outputs` are logits/probs and argmax is taken.
                     If False, `outputs` are already integer predictions.
    """
    targets = targets.long()
    # If outputs is 1D, treat it as predicted labels directly (naive baselines)
    if outputs.dim() == 1:
        preds = outputs.long()
    else:
        if from_logits:
            preds = outputs.argmax(dim=-1)
        else:
            preds = outputs.long()
    return (preds == targets).float().mean()


def classification_topk_accuracy(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    k: int = 3,
) -> torch.Tensor:
    """
    Top-k accuracy for multi-class classification.

    Args:
        outputs: (B, num_classes) logits or probabilities.
        targets: (B,) integer labels.
        k: number of top predictions to consider.
    """
    targets = targets.long()
    # If outputs is 1D (already labels), top-k reduces to top-1 accuracy
    if outputs.dim() == 1:
        preds = outputs.long()
        return (preds == targets).float().mean()

    _, topk = outputs.topk(k, dim=-1)  # (B, k)
    correct = (topk == targets.unsqueeze(-1)).any(dim=-1)
    return correct.float().mean()


# ---------------------------------------------------------------------------
# Task-level helper
# ---------------------------------------------------------------------------


def get_default_metrics(task: TaskType) -> Dict[str, Callable]:
    """
    Return a dictionary of metric name -> callable for a given task type.

    The call signature is always (preds_or_outputs, targets) -> scalar tensor.

    For PyTorch Lightning training, ``SequenceLightningModule`` and
    ``FMLightningModule`` compute **epoch-level (global)** metrics via
    TorchMetrics (correct pooled accuracy / R² across batches). These callables
    remain useful for scripts and per-batch debugging.
    """
    if task == "regression":
        return {
            "mse": regression_mse,
            "rmse": regression_rmse,
            "mae": regression_mae,
            "r2": regression_r2,
        }
    elif task == "classification":
        return {
            "accuracy": classification_accuracy,
            "top3_accuracy": lambda out, tgt: classification_topk_accuracy(
                out, tgt, k=3
            ),
        }
    else:
        raise ValueError(
            f"Unknown task type '{task}'. Expected 'regression' or 'classification'."
        )


__all__ = [
    "TaskType",
    "regression_mse",
    "regression_rmse",
    "regression_mae",
    "regression_r2",
    "classification_accuracy",
    "classification_topk_accuracy",
    "get_default_metrics",
]
