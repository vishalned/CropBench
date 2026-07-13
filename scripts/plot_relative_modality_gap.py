import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import glob

# Setup style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': True,
    'axes.spines.bottom': True,
    'xtick.bottom': True,
    'ytick.left': True,
})

OUTPUTS_DIR = "/home/vnedungadi/CropBench/outputs"
HAS_CROPFM_COMPARISON = {"exp-cropharvest", "exp-cybench_DE", "exp-cybench_SN", "exp-cybench_US", "exp-yieldsat"}

def get_metric(metrics, dataset_type):
    if dataset_type in ("cropharvest", "breizhcrop"):
        for k in ["test_f1_score", "test_f1score", "f1_score"]:
            if k in metrics: return metrics[k]
    elif dataset_type == "phenology":
        for k in ["test_mae", "mean_test_mae", "mean_mae", "mae"]:
            if k in metrics: return metrics[k]
    elif dataset_type == "cybench":
        return metrics.get("global_r2", None)
    elif dataset_type == "yieldsat":
        for k in ["test_r2", "global_r2", "r2"]:
            if k in metrics: return metrics[k]
    return None

def load_task_values(task):
    folder = task["folder"]
    dtype = task["dtype"]
    constrained_fs = "cropfm_comparison" if folder in HAS_CROPFM_COMPARISON else "all_features"

    rf_const_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "rf", constrained_fs, "*", "metrics.json"))
    rf_all_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "rf", "all_features", "*", "metrics.json"))
    cropfm_rf_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "cropfm", constrained_fs, "rf", "*", "metrics.json"))
    cropfm_full_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "cropfm", constrained_fs, "full", "*", "metrics.json"))

    def get_mean_value(paths):
        vals = []
        for p in paths:
            parts = p.split('/')
            if not parts[-2].isdigit():
                continue
            try:
                with open(p) as f:
                    d = json.load(f)
                val = get_metric(d.get("metrics", {}), dtype)
                if val is not None:
                    vals.append(float(val))
            except Exception:
                pass
        return float(np.mean(vals)) if vals else None

    val_rf_const = get_mean_value(rf_const_paths)
    val_rf_all = get_mean_value(rf_all_paths)
    val_cropfm_rf = get_mean_value(cropfm_rf_paths)
    val_cropfm_full = get_mean_value(cropfm_full_paths)

    # Fail loudly if critical results are missing
    if val_rf_const is None: raise ValueError(f"Missing RF constrained for {task['name']}")
    if val_rf_all is None: raise ValueError(f"Missing RF all features for {task['name']}")
    if val_cropfm_rf is None: raise ValueError(f"Missing CropFM + RF for {task['name']}")
    if task["has_finetuned"] and val_cropfm_full is None:
        raise ValueError(f"Missing CropFM finetuned for {task['name']}")

    return {
        "rf_const": val_rf_const,
        "rf_all": val_rf_all,
        "cropfm_rf": val_cropfm_rf,
        "cropfm_full": val_cropfm_full
    }

def main():
    # 7 tasks partitioned by metric type:
    r2_tasks = [
        {"id": "yield_de", "name": "Germany", "folder": "exp-cybench_DE", "dtype": "cybench", "invert": False, "has_finetuned": True},
        {"id": "yield_us", "name": "US", "folder": "exp-cybench_US", "dtype": "cybench", "invert": False, "has_finetuned": True},
        {"id": "yield_sn", "name": "Senegal", "folder": "exp-cybench_SN", "dtype": "cybench", "invert": False, "has_finetuned": True},
        {"id": "yield_arg", "name": "Argentina", "folder": "exp-yieldsat", "dtype": "yieldsat", "invert": False, "has_finetuned": True},
    ]
    
    mae_tasks = [
        {"id": "phenology", "name": "Germany", "folder": "exp-phenology", "dtype": "phenology", "invert": True, "has_finetuned": True},
    ]
    
    f1_tasks = [
        {"id": "crop_kenya", "name": "Kenya", "folder": "exp-cropharvest", "dtype": "cropharvest", "invert": False, "has_finetuned": True},
        {"id": "crop_france", "name": "France", "folder": "exp-breizhcrop", "dtype": "breizhcrop", "invert": False, "has_finetuned": True},
    ]

    # Create figure with 3 panels side-by-side (reduced size and task-proportionate width ratios)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.0, 3.2), gridspec_kw={'width_ratios': [2.5, 0.7, 1.3]}, facecolor='white')
    
    # Configure each panel with baseline line at y = 0
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor('white')
        ax.axhline(0, color='#000000', linestyle='-', linewidth=1.5, zorder=3)
    ax1.set_ylabel("$\Delta$ Performance", fontsize=10)

    bar_width = 0.15
    bar_offset = 0.18

    # 1. Plot R2 Panel
    ax1.set_title("Relative $R^2$ (\u2191)", fontsize=11, fontweight='semibold', pad=12)
    x_r2 = np.arange(len(r2_tasks)) * 0.6
    for idx, task in enumerate(r2_tasks):
        vals = load_task_values(task)
        base = vals["rf_const"]
        
        d_all = vals["rf_all"] - base
        d_cfm_rf = vals["cropfm_rf"] - base
        d_cfm_full = vals["cropfm_full"] - base if task["has_finetuned"] else 0.0
        
        # Plot grouped bars
        ax1.bar(x_r2[idx] - bar_offset, d_all, width=bar_width, color='#555555', edgecolor='#000000', linewidth=1.0, zorder=2)
        ax1.bar(x_r2[idx], d_cfm_rf, width=bar_width, color='#ffffff', edgecolor='#000000', linewidth=1.0, zorder=2)
        ax1.bar(x_r2[idx] + bar_offset, d_cfm_full, width=bar_width, color='#ffffff', edgecolor='#000000', linewidth=1.0, hatch='///', zorder=2)
        
    ax1.set_xticks(x_r2)
    ax1.set_xticklabels([t["name"] for t in r2_tasks], fontsize=10)
    ax1.set_xlabel("Yield Tasks", fontsize=10, labelpad=8)
    ax1.set_ylim(-0.25, 0.40)
    ax1.set_xlim(-0.35, 2.15)
    for sep in [0.3, 0.9, 1.5]:
        ax1.axvline(sep, color='#cbd5e1', linestyle='--', linewidth=0.8, zorder=1)

    # 2. Plot MAE Panel (lower is better, model - base)
    ax2.set_title("Relative MAE (\u2193)", fontsize=11, fontweight='semibold', pad=12)
    x_mae = np.arange(len(mae_tasks)) * 0.6
    for idx, task in enumerate(mae_tasks):
        vals = load_task_values(task)
        base = vals["rf_const"]
        
        # Plot model - baseline (better models have negative deltas)
        d_all = vals["rf_all"] - base
        d_cfm_rf = vals["cropfm_rf"] - base
        d_cfm_full = vals["cropfm_full"] - base if task["has_finetuned"] else 0.0
        
        ax2.bar(x_mae[idx] - bar_offset, d_all, width=bar_width, color='#555555', edgecolor='#000000', linewidth=1.0, zorder=2)
        ax2.bar(x_mae[idx], d_cfm_rf, width=bar_width, color='#ffffff', edgecolor='#000000', linewidth=1.0, zorder=2)
        ax2.bar(x_mae[idx] + bar_offset, d_cfm_full, width=bar_width, color='#ffffff', edgecolor='#000000', linewidth=1.0, hatch='///', zorder=2)
        
    ax2.set_xticks(x_mae)
    ax2.set_xticklabels([t["name"] for t in mae_tasks], fontsize=10)
    ax2.set_xlabel("Phenology Tasks", fontsize=10, labelpad=8)
    ax2.set_ylim(-2.5, 0.5)
    ax2.set_xlim(-0.35, 0.35)

    # 3. Plot F1-score Panel
    ax3.set_title("Relative F1-score (\u2191)", fontsize=11, fontweight='semibold', pad=12)
    x_f1 = np.arange(len(f1_tasks)) * 0.6
    for idx, task in enumerate(f1_tasks):
        vals = load_task_values(task)
        base = vals["rf_const"]
        
        d_all = vals["rf_all"] - base
        d_cfm_rf = vals["cropfm_rf"] - base
        d_cfm_full = vals["cropfm_full"] - base if task["has_finetuned"] else 0.0
        
        ax3.bar(x_f1[idx] - bar_offset, d_all, width=bar_width, color='#555555', edgecolor='#000000', linewidth=1.0, zorder=2)
        ax3.bar(x_f1[idx], d_cfm_rf, width=bar_width, color='#ffffff', edgecolor='#000000', linewidth=1.0, zorder=2)
        ax3.bar(x_f1[idx] + bar_offset, d_cfm_full, width=bar_width, color='#ffffff', edgecolor='#000000', linewidth=1.0, hatch='///', zorder=2)
        
    ax3.set_xticks(x_f1)
    ax3.set_xticklabels([t["name"] for t in f1_tasks], fontsize=10)
    ax3.set_xlabel("Crop Classification Tasks", fontsize=10, labelpad=8)
    ax3.set_ylim(-0.50, 0.20)
    ax3.set_xlim(-0.35, 0.95)
    ax3.axvline(0.3, color='#cbd5e1', linestyle='--', linewidth=0.8, zorder=1)

    # Clean styling and spacing
    plt.tight_layout()
    
    # Legend below the subplots
    legend_elements = [
        Line2D([0], [0], color='#000000', linestyle='-', linewidth=1.8, label='RF (constrained) [baseline]'),
        Patch(facecolor='#555555', edgecolor='#000000', linewidth=1.0, label='RF (all features)'),
        Patch(facecolor='#ffffff', edgecolor='#000000', linewidth=1.0, label='CropFM + RF'),
        Patch(facecolor='#ffffff', edgecolor='#000000', linewidth=1.0, hatch='///', label='CropFM (finetuned)')
    ]
    
    fig.legend(
        handles=legend_elements,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        frameon=False,
        fontsize=10,
        handletextpad=0.5,
        columnspacing=2.2
    )

    save_path = "plot_relative_modality_gap.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved relative modality gap bar chart to {save_path}")

if __name__ == "__main__":
    main()
