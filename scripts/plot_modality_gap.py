import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from collections import defaultdict
import glob

# Setup style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
    'xtick.bottom': False,
    'xtick.labelbottom': False,
    'ytick.left': False,
    'ytick.labelleft': False,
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
    val_cropfm_full = get_mean_value(cropfm_full_paths) if task["has_finetuned"] else None

    # Fail loudly if required values are missing
    if val_rf_const is None:
        raise ValueError(f"Missing RF Constrained results for '{task['name']}' (path patterns: {os.path.join(OUTPUTS_DIR, folder, 'rf', constrained_fs, '*', 'metrics.json')})")
    if val_rf_all is None:
        raise ValueError(f"Missing RF All Features results for '{task['name']}' (path patterns: {os.path.join(OUTPUTS_DIR, folder, 'rf', 'all_features', '*', 'metrics.json')})")
    if val_cropfm_rf is None:
        raise ValueError(f"Missing CropFM + RF results for '{task['name']}' (path patterns: {os.path.join(OUTPUTS_DIR, folder, 'cropfm', constrained_fs, 'rf', '*', 'metrics.json')})")
    if task["has_finetuned"] and val_cropfm_full is None:
        raise ValueError(f"Missing CropFM Finetuned results for '{task['name']}' (path patterns: {os.path.join(OUTPUTS_DIR, folder, 'cropfm', constrained_fs, 'full', '*', 'metrics.json')})")

    return {
        "rf_const": val_rf_const,
        "rf_all": val_rf_all,
        "cropfm_rf": val_cropfm_rf,
        "cropfm_full": val_cropfm_full,
    }

def get_model_averages(task):
    folder = task["folder"]
    dtype = task["dtype"]
    
    model_vals = defaultdict(list)
    
    # 1. Standard models (dataset/<model>/<feature_set>/<seed>/metrics.json)
    pattern1 = os.path.join(OUTPUTS_DIR, folder, "*", "*", "*", "metrics.json")
    for p in glob.glob(pattern1):
        parts = p.split('/')
        if not parts[-2].isdigit():
            continue
        model_name = parts[-4]
        if model_name == "cropfm":
            continue
        feature_set = parts[-3]
        try:
            with open(p) as f:
                d = json.load(f)
            val = get_metric(d.get("metrics", {}), dtype)
            if val is not None:
                model_vals[f"{model_name}_{feature_set}"].append(float(val))
        except Exception:
            pass
            
    # 2. CropFM models (dataset/cropfm/<feature_set>/<method>/<seed>/metrics.json)
    pattern2 = os.path.join(OUTPUTS_DIR, folder, "cropfm", "*", "*", "*", "metrics.json")
    for p in glob.glob(pattern2):
        parts = p.split('/')
        if not parts[-2].isdigit():
            continue
        feature_set = parts[-4]
        method = parts[-3]
        try:
            with open(p) as f:
                d = json.load(f)
            val = get_metric(d.get("metrics", {}), dtype)
            if val is not None:
                model_vals[f"cropfm_{feature_set}_{method}"].append(float(val))
        except Exception:
            pass
            
    # Compute average for each model/configuration
    averages = []
    for model_key, vals in model_vals.items():
        if vals:
            averages.append(float(np.mean(vals)))
            
    # Fallback to loaded values if nothing was parsed
    if not averages:
        loaded = load_task_values(task)
        averages = [loaded["rf_const"], loaded["rf_all"], loaded["cropfm_rf"]]
        if task["has_finetuned"] and loaded["cropfm_full"] is not None:
            averages.append(loaded["cropfm_full"])
            
    return averages

def format_val(val, task_id):
    if val is None:
        return "N/A"
    if task_id == "phenology":
        return f"{val:.2f}"
    return f"{val:.3f}"

def main():
    # Strict task order:
    # 1. Yield · Germany (R²)
    # 2. Yield · US (R²)
    # 3. Crop type · Kenya (F1)
    # 4. Crop type · France (F1)
    # 5. Phenology · Germany (MAE, lower is better)
    # 6. Yield · Argentina (R²)
    tasks_def = [
        {
            "id": "yield_de",
            "name": "Yield · Germany",
            "metric_name": "R²",
            "folder": "exp-cybench_DE",
            "dtype": "cybench",
            "invert": False,
            "has_finetuned": True
        },
        {
            "id": "yield_us",
            "name": "Yield · US",
            "metric_name": "R²",
            "folder": "exp-cybench_US",
            "dtype": "cybench",
            "invert": False,
            "has_finetuned": True
        },
        {
            "id": "yield_sn",
            "name": "Yield · Senegal",
            "metric_name": "R²",
            "folder": "exp-cybench_SN",
            "dtype": "cybench",
            "invert": False,
            "has_finetuned": True
        },
        {
            "id": "crop_kenya",
            "name": "Crop type · Kenya",
            "metric_name": "F1",
            "folder": "exp-cropharvest",
            "dtype": "cropharvest",
            "invert": False,
            "has_finetuned": True
        },
        {
            "id": "crop_france",
            "name": "Crop type · France",
            "metric_name": "F1",
            "folder": "exp-breizhcrop",
            "dtype": "breizhcrop",
            "invert": False,
            "has_finetuned": True
        },
        {
            "id": "phenology",
            "name": "Phenology · Germany",
            "metric_name": "MAE",
            "folder": "exp-phenology",
            "dtype": "phenology",
            "invert": True,
            "has_finetuned": True
        },
        {
            "id": "yield_arg",
            "name": "Yield · Argentina",
            "metric_name": "R²",
            "folder": "exp-yieldsat",
            "dtype": "yieldsat",
            "invert": False,
            "has_finetuned": True
        },
    ]

    # Load task values and find the global min/max across ALL models for normalization
    loaded_tasks = []
    for task in tasks_def:
        vals = load_task_values(task)
        
        # Get all observed values across ALL models to set global ranges
        all_obs = get_model_averages(task)
        v_min = min(all_obs)
        v_max = max(all_obs)
        
        task_data = task.copy()
        task_data["vals"] = vals
        task_data["v_min"] = v_min
        task_data["v_max"] = v_max
        loaded_tasks.append(task_data)

    # Set up coordinates: y=6.0 to y=0.0 (total 7 tasks)
    # Row 0 (Germany): y=6.0
    # Row 1 (US): y=5.0
    # Row 2 (Senegal): y=4.0
    # -- Dividing Line: y=3.5 --
    # Row 3 (Kenya): y=3.0
    # Row 4 (France): y=2.0
    # Row 5 (Phenology): y=1.0
    # Row 6 (Argentina): y=0.0
    y_coords = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]

    # Create figure layout
    # Width: 11.0 inches (1100px)
    # Height: 4.4 inches (440px)
    fig, ax = plt.subplots(figsize=(11.0, 4.4), facecolor='white')
    ax.set_facecolor('white')

    ax.set_ylim(-0.6, 6.6)
    # Natural buffer padding on both sides using xlim limits
    ax.set_xlim(-0.06, 1.06)

    # Dividing line between row 2 (index 1) and row 3 (index 2)
    # Stretches exactly across the track width (from x=0 to x=1)
    ax.plot([0, 1], [3.5, 3.5], color='#cbd5e1', linewidth=0.5, zorder=1)

    for idx, task in enumerate(loaded_tasks):
        y_i = y_coords[idx]
        vals = task["vals"]
        v_min = task["v_min"]
        v_max = task["v_max"]
        v_range = v_max - v_min if v_max > v_min else 1.0

        # Scaling function (using global range, mapped to [0.05, 0.95] to provide a buffer)
        def scale(v):
            if v is None:
                return None
            if task["invert"]:
                # MAE (lower is better): lowest value maps to 1 (right)
                norm = (v_max - v) / v_range
            else:
                norm = (v - v_min) / v_range
            return 0.05 + 0.90 * norm

        x_const = scale(vals["rf_const"])
        x_all = scale(vals["rf_all"])
        x_cropfm_rf = scale(vals["cropfm_rf"])
        x_cropfm_full = scale(vals["cropfm_full"]) if task["has_finetuned"] else None

        # Draw track baseline (0.5px, light gray)
        ax.plot([0, 1], [y_i, y_i], color='#cbd5e1', linewidth=0.5, zorder=1)

        # Gap Band logic:
        # Shaded rectangle from x-position of RF-constrained to x-position of RF-all-features
        # Draw only if gap >= 0.01 normalized
        gap_norm = abs(x_all - x_const) / 0.90
        
        if gap_norm >= 0.01:
            x_left = min(x_const, x_all)
            x_right = max(x_const, x_all)
            
            # Shaded gap band using simple hlines
            ax.hlines(y_i, xmin=x_left, xmax=x_right, colors='#3b82f6', alpha=0.10, linewidth=18.0, zorder=2)
            
            # Borders (dashed vertical lines at 25% opacity)
            ax.vlines([x_left, x_right], ymin=y_i - 0.1875, ymax=y_i + 0.1875, colors='#3b82f6', linestyles='dashed', alpha=0.25, linewidth=1.2, zorder=3)

        # Reference line (solid vertical line, 2px, medium gray) at x-position of RF all features
        ax.vlines(x_all, ymin=y_i - 0.3125, ymax=y_i + 0.3125, colors='#6B7280', linestyles='solid', linewidth=2.0, zorder=4)

        # Plot dots
        # RF constrained: Open circle, 11px diameter, border 1.5px gray (#6B7280), fill white
        ax.plot(x_const, y_i, marker='o', mfc='white', mec='#6B7280', mew=1.5, ms=11.0, zorder=5)
        
        # CropFM + RF: Filled circle, 11px diameter, coral (#D85A30)
        ax.plot(x_cropfm_rf, y_i, marker='o', mfc='#D85A30', mec='#D85A30', ms=11.0, zorder=5)
        
        # CropFM finetuned: Filled diamond (9px, amber #BA7517)
        # Show only on: Kenya, France, Argentina
        if task["has_finetuned"] and x_cropfm_full is not None:
            ax.plot(x_cropfm_full, y_i, marker='D', mfc='#BA7517', mec='#BA7517', ms=9.0, zorder=5)

        # Left-side row labels (right-aligned)
        ax.text(-0.04, y_i + 0.15, task["name"], fontsize=12, fontweight='semibold', color='#111827', ha='right', va='center')
        ax.text(-0.04, y_i - 0.18, task["metric_name"], fontsize=10, color='#6B7280', ha='right', va='center')

        # Right-side annotations (left-aligned)
        rf_text = f"RF: {format_val(vals['rf_const'], task['id'])} → {format_val(vals['rf_all'], task['id'])}"
        fm_text = f"FM: {format_val(vals['cropfm_rf'], task['id'])}"
        if task["has_finetuned"] and vals["cropfm_full"] is not None:
            fm_text += f" (FT: {format_val(vals['cropfm_full'], task['id'])})"
        
        annotation = f"{rf_text}  |  {fm_text}"
        ax.text(1.04, y_i, annotation, fontsize=10, color='#6B7280', ha='left', va='center')

    # Remove axes lines/ticks
    ax.axis('off')

    # Legend underneath
    legend_elements = [
        Line2D([0], [0], marker='o', color='none', markeredgecolor='#6B7280', markeredgewidth=1.5, markersize=9, label='RF (constrained modalities)'),
        Line2D([0], [0], marker='|', color='#6B7280', markeredgewidth=2.0, markersize=12, linestyle='None', label='RF (all features)'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='#D85A30', markeredgecolor='none', markersize=9, label='CropFM + RF'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#BA7517', markeredgecolor='none', markersize=9, label='CropFM (finetuned)'),
    ]

    ax.legend(
        handles=legend_elements,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        frameon=False,
        fontsize=10,
        handletextpad=0.5,
        columnspacing=2.8  # Corresponds to ~28px column spacing
    )

    save_path = "plot_modality_gap.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved horizontal modality gap chart to {save_path}")

if __name__ == "__main__":
    main()
