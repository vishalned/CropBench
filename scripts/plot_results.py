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
    'rf':          '#94a3b8',
    'lstm':        '#60a5fa',
    'transformer': '#34d399',
    'cropfm_rf':   '#fb923c',
    'cropfm_full': '#f43f5e',
}

MODEL_LABELS = {
    'rf':          'RF',
    'lstm':        'LSTM',
    'transformer': 'Transformer',
    'cropfm_rf':   'CropFM (RF)',
    'cropfm_full': 'CropFM (Full)',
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

# Which datasets have a meaningful cropfm_comparison split
HAS_CROPFM_COMPARISON = {"exp-cropharvest", "exp-cybench_DE", "exp-cybench_SN", "exp-cybench_US", "exp-yieldsat"}

MODEL_ORDER = ['rf', 'lstm', 'transformer', 'cropfm_rf', 'cropfm_full']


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


def parse_results_for_feature_set(feature_set):
    """Returns: {dataset_folder: {model: [values]}} for a single feature_set."""
    results = defaultdict(lambda: defaultdict(list))

    for (folder, display, dtype, metric_label) in DATASET_DEFS:
        # Datasets without a separate cropfm_comparison always use all_features
        actual_fs = feature_set if folder in HAS_CROPFM_COMPARISON else "all_features"

        # Pattern 1: standard models  (dataset/<model>/<feature_set>/<seed>/metrics.json)
        for filepath in glob.glob(os.path.join(OUTPUTS_DIR, folder, "*", actual_fs, "*", "metrics.json")):
            parts = filepath.split('/')
            model = parts[-4]
            if model == "cropfm":
                continue
            try:
                d = json.load(open(filepath))
                val = get_metric(d.get("metrics", {}), dtype)
                if val is not None:
                    results[folder][model].append(float(val))
            except Exception as e:
                print(f"Error parsing {filepath}: {e}")

        # Pattern 2: cropfm  (dataset/cropfm/<feature_set>/<method>/<seed>/metrics.json)
        for filepath in glob.glob(os.path.join(OUTPUTS_DIR, folder, "cropfm", actual_fs, "*", "*", "metrics.json")):
            parts = filepath.split('/')
            finetune_method = parts[-3]
            model = f"cropfm_{finetune_method}"
            try:
                d = json.load(open(filepath))
                val = get_metric(d.get("metrics", {}), dtype)
                if val is not None:
                    results[folder][model].append(float(val))
            except Exception as e:
                print(f"Error parsing {filepath}: {e}")

    return results


def plot_feature_set(results, feature_set_label, output_file):
    num_datasets = len(DATASET_DEFS)
    fig, axes = plt.subplots(1, num_datasets, figsize=(2.8 * num_datasets, 3.2))
    if num_datasets == 1:
        axes = [axes]

    for ax, (folder, display, dtype, metric_label) in zip(axes, DATASET_DEFS):
        dataset_data = results.get(folder, {})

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

    fig.suptitle(feature_set_label, fontsize=10, fontweight='bold', y=1.02)
    plt.tight_layout(pad=1.0)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_file}")


def print_table(results, feature_set_label):
    print(f"\n=== {feature_set_label} ===")
    print(f"{'Dataset':<20} {'Model':<16}  {'Mean':>8}  {'Std':>7}")
    print("-" * 58)
    for (folder, display, dtype, metric_label) in DATASET_DEFS:
        for model in MODEL_ORDER:
            vals = results[folder].get(model, [])
            if vals:
                print(f"{display:<20} {MODEL_LABELS[model]:<16}  {np.mean(vals):>8.4f}  {np.std(vals):>7.4f}")


if __name__ == "__main__":
    for fs, label, outfile in [
        ("all_features",      "All Features",      "plot_all_features.png"),
        ("cropfm_comparison", "CropFM Comparison", "plot_cropfm_comparison.png"),
    ]:
        r = parse_results_for_feature_set(fs)
        print_table(r, label)
        plot_feature_set(r, label, outfile)
