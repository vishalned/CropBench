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

    rf_all_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "rf", "all_features", "*", "metrics.json"))
    galileo_rf_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "galileo", "FM_comparison", "rf", "*", "metrics.json"))
    galileo_full_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "galileo", "FM_comparison", "full", "*", "metrics.json"))
    cropfm_rf_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "cropfm", constrained_fs, "rf", "*", "metrics.json"))
    cropfm_full_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "cropfm", constrained_fs, "full", "*", "metrics.json"))
    tabpfn_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "tabpfn", "all_features", "*", "metrics.json"))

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

    val_rf_all = get_mean_value(rf_all_paths)
    val_gal_rf = get_mean_value(galileo_rf_paths)
    val_gal_full = get_mean_value(galileo_full_paths)
    val_cfm_rf = get_mean_value(cropfm_rf_paths)
    val_cfm_full = get_mean_value(cropfm_full_paths)
    val_tabpfn = get_mean_value(tabpfn_paths)

    if val_rf_all is None:
        raise ValueError(f"Missing RF (all features) baseline for {task['name']}")

    # Use Galileo RF features model
    val_galileo = val_gal_rf

    # Use CropFM RF features model
    val_cropfm = val_cfm_rf

    return {
        "rf_all": val_rf_all,
        "galileo": val_galileo,
        "cropfm": val_cropfm,
        "tabpfn": val_tabpfn
    }

def main():
    r2_tasks = [
        {"id": "yield_de", "name": "Germany", "folder": "exp-cybench_DE", "dtype": "cybench", "invert": False},
        {"id": "yield_us", "name": "US", "folder": "exp-cybench_US", "dtype": "cybench", "invert": False},
        {"id": "yield_sn", "name": "Senegal", "folder": "exp-cybench_SN", "dtype": "cybench", "invert": False},
        {"id": "yield_arg", "name": "Argentina", "folder": "exp-yieldsat", "dtype": "yieldsat", "invert": False},
    ]
    
    mae_tasks = [
        {"id": "phenology", "name": "Germany", "folder": "exp-phenology", "dtype": "phenology", "invert": True},
    ]
    
    f1_tasks = [
        {"id": "crop_kenya", "name": "Kenya", "folder": "exp-cropharvest", "dtype": "cropharvest", "invert": False},
        {"id": "crop_france", "name": "France", "folder": "exp-breizhcrop", "dtype": "breizhcrop", "invert": False},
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
    
    r2_data = []
    all_r2_deltas = []
    for idx, task in enumerate(r2_tasks):
        vals = load_task_values(task)
        base = vals["rf_all"]
        d_gal = vals["galileo"] - base if vals["galileo"] is not None else 0.0
        d_cfm = vals["cropfm"] - base if vals["cropfm"] is not None else 0.0
        d_tab = (vals["tabpfn"] - base) if vals["tabpfn"] is not None else None
        
        r2_data.append((d_gal, d_cfm, d_tab))
        all_r2_deltas.extend([d_gal, d_cfm])
        if d_tab is not None:
            all_r2_deltas.append(d_tab)
            
    max_abs_r2 = max(abs(d) for d in all_r2_deltas) if all_r2_deltas else 0.1
    r2_limit = max(max_abs_r2 * 1.15, 0.05)
    
    for idx, (d_gal, d_cfm, d_tab) in enumerate(r2_data):
        ax1.bar(x_r2[idx] - bar_offset, d_gal, width=bar_width, color='#555555', edgecolor='#000000', linewidth=1.0, zorder=2)
        ax1.bar(x_r2[idx], d_cfm, width=bar_width, color='#ffffff', edgecolor='#000000', linewidth=1.0, hatch='///', zorder=2)
        if d_tab is not None:
            ax1.bar(x_r2[idx] + bar_offset, d_tab, width=bar_width, color='#cccccc', edgecolor='#000000', linewidth=1.0, zorder=2)
            
    ax1.set_xticks(x_r2)
    ax1.set_xticklabels([t["name"] for t in r2_tasks], fontsize=10)
    ax1.set_xlabel("Yield Estimation", fontsize=10, labelpad=8)
    ax1.set_ylim(-r2_limit, r2_limit)
    ax1.set_xlim(-0.35, 2.15)
    for sep in [0.3, 0.9, 1.5]:
        ax1.axvline(sep, color='#cbd5e1', linestyle='--', linewidth=0.8, zorder=1)

    # 2. Plot MAE Panel (lower is better, base - val so positive is improvement)
    ax2.set_title("Relative MAE (\u2191)", fontsize=11, fontweight='semibold', pad=12)
    x_mae = np.arange(len(mae_tasks)) * 0.6
    
    mae_data = []
    all_mae_deltas = []
    for idx, task in enumerate(mae_tasks):
        vals = load_task_values(task)
        base = vals["rf_all"]
        d_gal = base - vals["galileo"] if vals["galileo"] is not None else 0.0
        d_cfm = base - vals["cropfm"] if vals["cropfm"] is not None else 0.0
        d_tab = (base - vals["tabpfn"]) if vals["tabpfn"] is not None else None
        
        mae_data.append((d_gal, d_cfm, d_tab))
        all_mae_deltas.extend([d_gal, d_cfm])
        if d_tab is not None:
            all_mae_deltas.append(d_tab)
            
    max_abs_mae = max(abs(d) for d in all_mae_deltas) if all_mae_deltas else 1.0
    mae_limit = max(max_abs_mae * 1.15, 0.5)
    
    for idx, (d_gal, d_cfm, d_tab) in enumerate(mae_data):
        ax2.bar(x_mae[idx] - bar_offset, d_gal, width=bar_width, color='#555555', edgecolor='#000000', linewidth=1.0, zorder=2)
        ax2.bar(x_mae[idx], d_cfm, width=bar_width, color='#ffffff', edgecolor='#000000', linewidth=1.0, hatch='///', zorder=2)
        if d_tab is not None:
            ax2.bar(x_mae[idx] + bar_offset, d_tab, width=bar_width, color='#cccccc', edgecolor='#000000', linewidth=1.0, zorder=2)
            
    ax2.set_xticks(x_mae)
    ax2.set_xticklabels([t["name"] for t in mae_tasks], fontsize=10)
    ax2.set_xlabel("Phenology Estimation", fontsize=10, labelpad=8)
    ax2.set_ylim(-mae_limit, mae_limit)
    ax2.set_xlim(-0.35, 0.35)

    # 3. Plot F1-score Panel
    ax3.set_title("Relative F1-score (\u2191)", fontsize=11, fontweight='semibold', pad=12)
    x_f1 = np.arange(len(f1_tasks)) * 0.6
    
    f1_data = []
    all_f1_deltas = []
    for idx, task in enumerate(f1_tasks):
        vals = load_task_values(task)
        base = vals["rf_all"]
        d_gal = vals["galileo"] - base if vals["galileo"] is not None else 0.0
        d_cfm = vals["cropfm"] - base if vals["cropfm"] is not None else 0.0
        d_tab = (vals["tabpfn"] - base) if vals["tabpfn"] is not None else None
        
        f1_data.append((d_gal, d_cfm, d_tab))
        all_f1_deltas.extend([d_gal, d_cfm])
        if d_tab is not None:
            all_f1_deltas.append(d_tab)
            
    max_abs_f1 = max(abs(d) for d in all_f1_deltas) if all_f1_deltas else 0.1
    f1_limit = max(max_abs_f1 * 1.15, 0.05)
    
    for idx, (d_gal, d_cfm, d_tab) in enumerate(f1_data):
        ax3.bar(x_f1[idx] - bar_offset, d_gal, width=bar_width, color='#555555', edgecolor='#000000', linewidth=1.0, zorder=2)
        ax3.bar(x_f1[idx], d_cfm, width=bar_width, color='#ffffff', edgecolor='#000000', linewidth=1.0, hatch='///', zorder=2)
        if d_tab is not None:
            ax3.bar(x_f1[idx] + bar_offset, d_tab, width=bar_width, color='#cccccc', edgecolor='#000000', linewidth=1.0, zorder=2)
            
    ax3.set_xticks(x_f1)
    ax3.set_xticklabels([t["name"] for t in f1_tasks], fontsize=10)
    ax3.set_xlabel("Crop Type Mapping", fontsize=10, labelpad=8)
    ax3.set_ylim(-f1_limit, f1_limit)
    ax3.set_xlim(-0.35, 0.95)
    ax3.axvline(0.3, color='#cbd5e1', linestyle='--', linewidth=0.8, zorder=1)

    # Clean styling and spacing
    plt.tight_layout()
    
    # Legend below the subplots
    legend_elements = [
        Line2D([0], [0], color='#000000', linestyle='-', linewidth=1.8, label='RF (all features) [baseline]'),
        Patch(facecolor='#555555', edgecolor='#000000', linewidth=1.0, label='Galileo'),
        Patch(facecolor='#ffffff', edgecolor='#000000', linewidth=1.0, hatch='///', label='CropFM'),
        Patch(facecolor='#cccccc', edgecolor='#000000', linewidth=1.0, label='TabPFN')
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

    # Print summary to terminal
    print("\n" + "=" * 60)
    print("RELATIVE PERFORMANCE GAP ANALYSIS")
    print("=" * 60)
    
    print("\n--- Relative R2 (Yield Tasks) ---")
    for task in r2_tasks:
        vals = load_task_values(task)
        base = vals["rf_all"]
        print(f"\n{task['name']}:")
        print(f"  Baseline (RF all): {base:.3f}")
        for m_key in ["galileo", "cropfm", "tabpfn"]:
            val = vals[m_key]
            if val is not None:
                delta = val - base
                print(f"  - {m_key.capitalize():8s}: {val:.3f} (Relative: {delta:+.3f})")
            else:
                print(f"  - {m_key.capitalize():8s}: N/A")

    print("\n--- Relative MAE (Phenology Tasks) ---")
    for task in mae_tasks:
        vals = load_task_values(task)
        base = vals["rf_all"]
        print(f"\n{task['name']}:")
        print(f"  Baseline (RF all): {base:.2f}")
        for m_key in ["galileo", "cropfm", "tabpfn"]:
            val = vals[m_key]
            if val is not None:
                delta = base - val
                print(f"  - {m_key.capitalize():8s}: {val:.2f} (Relative Improvement: {delta:+.2f})")
            else:
                print(f"  - {m_key.capitalize():8s}: N/A")

    print("\n--- Relative F1-score (Crop Classification Tasks) ---")
    for task in f1_tasks:
        vals = load_task_values(task)
        base = vals["rf_all"]
        print(f"\n{task['name']}:")
        print(f"  Baseline (RF all): {base:.3f}")
        for m_key in ["galileo", "cropfm", "tabpfn"]:
            val = vals[m_key]
            if val is not None:
                delta = val - base
                print(f"  - {m_key.capitalize():8s}: {val:.3f} (Relative: {delta:+.3f})")
            else:
                print(f"  - {m_key.capitalize():8s}: N/A")
    print("=" * 60 + "\n")

    save_path = "plot_relative_modality_gap.png"
    save_path_pdf = "plot_relative_modality_gap.pdf"
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(save_path_pdf, bbox_inches='tight', facecolor='white', format='pdf')
    plt.close()
    print(f"Saved relative modality gap bar chart to {save_path} and {save_path_pdf}")

if __name__ == "__main__":
    main()
