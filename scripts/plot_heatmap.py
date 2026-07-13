import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import glob

# Setup style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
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

    rf_all_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "rf", "all_features", "*", "metrics.json"))
    lstm_all_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "lstm", "all_features", "*", "metrics.json"))
    trans_all_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "transformer", "all_features", "*", "metrics.json"))
    galileo_rf_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "galileo", "FM_comparison", "rf", "*", "metrics.json"))
    galileo_full_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "galileo", "FM_comparison", "full", "*", "metrics.json"))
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

    # Load each model's values
    val_rf = get_mean_value(rf_all_paths)
    val_lstm = get_mean_value(lstm_all_paths)
    val_trans = get_mean_value(trans_all_paths)
    val_gal_rf = get_mean_value(galileo_rf_paths)
    val_gal_full = get_mean_value(galileo_full_paths)
    val_cfm_rf = get_mean_value(cropfm_rf_paths)
    val_cfm_full = get_mean_value(cropfm_full_paths)

    # Fail loudly if any is missing
    if val_rf is None: raise ValueError(f"Missing RF for '{task['name']}'")
    if val_lstm is None: raise ValueError(f"Missing LSTM for '{task['name']}'")
    if val_trans is None: raise ValueError(f"Missing Transformer for '{task['name']}'")
    if val_gal_rf is None: raise ValueError(f"Missing Galileo + RF for '{task['name']}'")
    if val_gal_full is None: raise ValueError(f"Missing Galileo (finetuned) for '{task['name']}'")
    if val_cfm_rf is None: raise ValueError(f"Missing CropFM + RF for '{task['name']}'")
    if val_cfm_full is None: raise ValueError(f"Missing CropFM (finetuned) for '{task['name']}'")

    return {
        "rf": val_rf,
        "lstm": val_lstm,
        "transformer": val_trans,
        "galileo_rf": val_gal_rf,
        "galileo_full": val_gal_full,
        "cropfm_rf": val_cfm_rf,
        "cropfm_full": val_cfm_full,
    }

def format_raw_val(val, task_id):
    if task_id == "phenology":
        return f"{val:.2f}"
    return f"{val:.3f}"

def main():
    # Columns in order:
    # 1. Crop type · Kenya (F1 ↑)
    # 2. Crop type · France (F1 ↑)
    # 3. Yield · Germany (R² ↑)
    # 4. Yield · US (R² ↑)
    # 5. Phenology · Germany (MAE ↓)
    # 6. Yield · Argentina (R² ↑)
    tasks_def = [
        {
            "id": "crop_kenya",
            "name": "Crop type\nKenya\n(F1 \u2191)",
            "folder": "exp-cropharvest",
            "dtype": "cropharvest",
            "invert": False
        },
        {
            "id": "crop_france",
            "name": "Crop type\nFrance\n(F1 \u2191)",
            "folder": "exp-breizhcrop",
            "dtype": "breizhcrop",
            "invert": False
        },
        {
            "id": "yield_de",
            "name": "Yield\nGermany\n(R\u00b2 \u2191)",
            "folder": "exp-cybench_DE",
            "dtype": "cybench",
            "invert": False
        },
        {
            "id": "yield_us",
            "name": "Yield\nUS\n(R\u00b2 \u2191)",
            "folder": "exp-cybench_US",
            "dtype": "cybench",
            "invert": False
        },
        {
            "id": "yield_sn",
            "name": "Yield\nSenegal\n(R\u00b2 \u2191)",
            "folder": "exp-cybench_SN",
            "dtype": "cybench",
            "invert": False
        },
        {
            "id": "phenology",
            "name": "Phenology\nGermany\n(MAE \u2193)",
            "folder": "exp-phenology",
            "dtype": "phenology",
            "invert": True
        },
        {
            "id": "yield_arg",
            "name": "Yield\nArgentina\n(R\u00b2 \u2191)",
            "folder": "exp-yieldsat",
            "dtype": "yieldsat",
            "invert": False
        },
    ]

    models_def = [
        {"key": "rf", "name": "RF"},
        {"key": "lstm", "name": "LSTM"},
        {"key": "transformer", "name": "Transformer"},
        {"key": "galileo_rf", "name": "Galileo + RF"},
        {"key": "galileo_full", "name": "Galileo (finetuned)"},
        {"key": "cropfm_rf", "name": "CropFM + RF"},
        {"key": "cropfm_full", "name": "CropFM (finetuned)"},
    ]

    # Load results
    loaded_cols = []
    for t in tasks_def:
        vals = load_task_values(t)
        
        # Calculate rank of each model (1 is best, M is worst)
        numeric_vals = [vals[m["key"]] for m in models_def]
        sorted_indices = sorted(range(len(numeric_vals)), key=lambda i: numeric_vals[i], reverse=not t["invert"])
        
        ranks = [0] * len(numeric_vals)
        for rank, idx in enumerate(sorted_indices):
            ranks[idx] = rank + 1
            
        # Normalize strictly by rank: best (rank 1) -> 1.0, worst (rank M) -> 0.0
        M = len(models_def)
        normalized_vals = {}
        for idx, m in enumerate(models_def):
            r = ranks[idx]
            p = (M - r) / (M - 1) if M > 1 else 1.0
            normalized_vals[m["key"]] = p
            
        col_data = t.copy()
        col_data["raw_vals"] = vals
        col_data["norm_vals"] = normalized_vals
        loaded_cols.append(col_data)

    # Put data into a 2D numpy array of shape (7, 6)
    data = np.zeros((len(models_def), len(tasks_def)))
    texts = []

    for r_idx, m in enumerate(models_def):
        row_texts = []
        for c_idx, col in enumerate(loaded_cols):
            p = col["norm_vals"][m["key"]]
            # Clamp to [0.0, 1.0] to prevent color mapping issues
            data[r_idx, c_idx] = max(0.0, min(1.0, p))
            
            raw_text = format_raw_val(col["raw_vals"][m["key"]], col["id"])
            if p >= 0.98:
                raw_text = f"{raw_text}*"
            row_texts.append(raw_text)
        texts.append(row_texts)

    # Standard matplotlib figure creation (margins handled by bbox_inches='tight')
    fig, ax = plt.subplots(figsize=(9.2, 5.0), facecolor='white')
    ax.set_facecolor('white')

    # Draw standard heatmap with custom gradient from white to #596F8C
    cmap_custom = LinearSegmentedColormap.from_list("custom_cmap", ["#ffffff", "#596F8C"])
    im = ax.imshow(data, cmap=cmap_custom, aspect="auto")

    # Configure axes ticks
    task_labels = [col["name"] for col in loaded_cols]
    ax.set_xticks(range(len(loaded_cols)))
    ax.set_xticklabels(task_labels, fontsize=10, ha='center')
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')

    model_labels = [m["name"] for m in models_def]
    ax.set_yticks(range(len(models_def)))
    ax.set_yticklabels(model_labels, fontsize=10, ha='right')

    # Add text annotations in each cell
    for r_idx in range(len(models_def)):
        for c_idx in range(len(loaded_cols)):
            p = data[r_idx, c_idx]
            # Use white text on dark backgrounds, clean slate dark color on light
            text_color = "#ffffff" if p > 0.55 else "#1e293b"
            fw = 'bold' if p >= 0.98 else 'normal'
            
            ax.text(c_idx, r_idx, texts[r_idx][c_idx],
                    ha="center", va="center",
                    color=text_color, fontsize=10, fontweight=fw)

    # Add grid lines exactly at cell boundaries using minor ticks
    ax.set_xticks(np.arange(len(loaded_cols)) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(models_def)) - 0.5, minor=True)
    ax.grid(which="minor", color="#cbd5e1", linestyle='-', linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Remove major ticks
    ax.tick_params(which="major", bottom=False, left=False, top=False)

    # Remove outer spines
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Save to file
    save_path = "plot_performance_heatmap.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved performance heatmap plot to {save_path}")

if __name__ == "__main__":
    main()
