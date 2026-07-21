import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from collections import defaultdict
import glob

plt.rcParams.update({
    'font.family': 'sans-serif',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.size': 8.0,
    'axes.labelsize': 8.0,
    'axes.titlesize': 9.0,
    'xtick.labelsize': 7.0,
    'ytick.labelsize': 7.0,
})

PALETTE = {
    'galileo_rf':   '#fb923c',
    'galileo_full': '#f43f5e',
}

MODEL_LABELS = {
    'galileo_rf':   'Galileo (RF)',
    'galileo_full': 'Galileo (Full)',
}

OUTPUTS_DIR = "/home/vnedungadi/CropBench/outputs"

# (folder, display_name, dataset_type, metric_label)
DATASET_DEFS = [
    ("exp-cropharvest",  "CropHarvest",   "cropharvest",  "F1-Score"),
    ("exp-cybench_DE",   "CyBench (DE)",  "cybench",      "R²"),
    ("exp-cybench_SN",   "CyBench (SN)",  "cybench",      "R²"),
    ("exp-cybench_US",   "CyBench (US)",  "cybench",      "R²"),
    ("exp-phenology",    "Phenology",     "phenology",    "MAE"),
    ("exp-breizhcrop",   "BreizhCrop",    "breizhcrop",   "F1-Score"),
    ("exp-yieldsat",     "YieldSat",      "yieldsat",     "R²"),
]

MODEL_ORDER = ['galileo_rf', 'galileo_full']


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
        return metrics.get("test_r2", None)
    return None


def parse_results():
    """Returns: {dataset_folder: {model: [values]}} for Galileo results."""
    results = defaultdict(lambda: defaultdict(list))

    for (folder, display, dtype, metric_label) in DATASET_DEFS:
        # Galileo comparison uses FM_comparison folder structure:
        # outputs/<dataset_folder>/galileo/FM_comparison/<method>/<seed>/metrics.json
        pattern = os.path.join(OUTPUTS_DIR, folder, "galileo", "FM_comparison", "*", "*", "metrics.json")
        for filepath in glob.glob(pattern):
            parts = filepath.split('/')
            if not parts[-2].isdigit():
                continue
            finetune_method = parts[-3]
            model = f"galileo_{finetune_method}"
            try:
                d = json.load(open(filepath))
                val = get_metric(d.get("metrics", {}), dtype)
                if val is not None:
                    results[folder][model].append(float(val))
            except Exception as e:
                print(f"Error parsing {filepath}: {e}")

    return results


def plot_results(results, title_label, output_file):
    num_datasets = len(DATASET_DEFS)
    fig, axes = plt.subplots(1, num_datasets, figsize=(2.8 * num_datasets, 3.2))
    if num_datasets == 1:
        axes = [axes]

    for ax, (folder, display, dtype, metric_label) in zip(axes, DATASET_DEFS):
        dataset_data = results.get(folder, {})

        # Check if there is any data to plot for this dataset
        has_data = any(model in dataset_data and dataset_data[model] for model in MODEL_ORDER)
        if not has_data:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
            ax.set_title(f"{display}\n({metric_label})", fontweight='bold', pad=5)
            ax.set_xticks([])
            continue

        for i, model in enumerate(MODEL_ORDER):
            vals = dataset_data.get(model, [])
            if not vals:
                continue
            mean = np.mean(vals)
            std = np.std(vals)
            ax.bar(
                i, mean, width=0.6,
                color=PALETTE[model],
                yerr=std, capsize=3,
                error_kw={"linewidth": 1.0, "ecolor": "#2c3e50"},
                edgecolor="#2c3e50", linewidth=0.6, zorder=3,
            )

        ax.set_title(f"{display}\n({metric_label})", fontweight='bold', pad=5)
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=35, ha='right', fontsize=6.5)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        ax.grid(axis='y', linestyle='--', alpha=0.35, zorder=0)
        ax.tick_params(axis='both', labelsize=6.5)

    fig.suptitle(title_label, fontsize=10, fontweight='bold', y=1.02)
    plt.tight_layout(pad=1.0)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_file}")


def print_table(results, title_label):
    print(f"\n=== {title_label} ===")
    print(f"{'Dataset':<20} {'Model':<16}  {'Mean':>8}  {'Std':>7}")
    print("-" * 58)
    for (folder, display, dtype, metric_label) in DATASET_DEFS:
        for model in MODEL_ORDER:
            vals = results[folder].get(model, [])
            if vals:
                print(f"{display:<20} {MODEL_LABELS[model]:<16}  {np.mean(vals):>8.4f}  {np.std(vals):>7.4f}")


if __name__ == "__main__":
    r = parse_results()
    print_table(r, "Galileo Results")
    plot_results(r, "Galileo Results", "plot_galileo_comparison.png")
