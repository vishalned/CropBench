import os
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import glob

# --- Style Setup ---
plt.rcParams.update({
    'font.family': 'sans-serif',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.size': 8.0,
    'axes.labelsize': 8.0,
    'axes.titlesize': 9.0,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
})

PALETTE = {
    'rf': '#94a3b8',          # Sleek slate gray
    'lstm': '#60a5fa',        # Modern soft blue
    'transformer': '#34d399', # Modern soft mint green
    'cropfm': '#f43f5e',      # Red
}

# Constants
OUTPUTS_DIR = "/home/vnedungadi/CropBench/outputs"
DATASETS = ["exp-cropharvest", "exp-cybench_DE", "exp-cybench_SN", "exp-cybench_US"]
FEATURE_SETS = ["all_features", "cropfm_comparison"]

def get_metric(metrics, dataset):
    if "cropharvest" in dataset:
        # F1 score
        if "f1_score" in metrics: return metrics["f1_score"]
        if "test_f1score" in metrics: return metrics["test_f1score"]
        if "test_f1_score" in metrics: return metrics["test_f1_score"]
    else:
        # Global R2
        if "global_r2" in metrics: return metrics["global_r2"]
        if "mean_r2" in metrics: return metrics["mean_r2"] # fallback
        if "mean_test_r2" in metrics: return metrics["mean_test_r2"] # fallback
    return None

def parse_results():
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    
    for dataset in DATASETS:
        for feature_set in FEATURE_SETS:
            search_path = os.path.join(OUTPUTS_DIR, dataset, "*", feature_set, "*", "metrics.json")
            for filepath in glob.glob(search_path):
                parts = filepath.split('/')
                # /home/.../outputs/exp-cropharvest/rf/all_features/128/metrics.json
                model = parts[-4]
                
                with open(filepath, 'r') as f:
                    try:
                        data = json.load(f)
                        metrics = data.get("metrics", {})
                        val = get_metric(metrics, dataset)
                        if val is not None:
                            results[feature_set][dataset][model].append(val)
                    except Exception as e:
                        print(f"Error parsing {filepath}: {e}")
                        
    return results

from matplotlib.ticker import MultipleLocator

def plot_subplot(ax, dataset_data, title, is_cropharvest):
    model_order = ['rf', 'lstm', 'transformer', 'cropfm']
    y_labels = ['Random Forest', 'LSTM', 'Transformer', 'CropFM']
    
    bxp_stats = []
    positions = []
    colors = []
    
    for i, model in enumerate(model_order):
        if model not in dataset_data or not dataset_data[model]:
            continue
            
        vals = dataset_data[model]
        mean = np.mean(vals)
        std = np.std(vals)
        
        # Calculate box plot quantiles using mean and std (normal distribution approximation)
        q1 = mean - 0.6745 * std
        q3 = mean + 0.6745 * std
        med = mean
        whislo = mean - 1.5 * std
        whishi = mean + 1.5 * std
        
        bxp_stats.append({
            'med': med,
            'q1': q1,
            'q3': q3,
            'whislo': whislo,
            'whishi': whishi,
            'mean': mean,
        })
        positions.append(i + 1)
        colors.append(PALETTE.get(model, '#a8a29e'))
        
    if not bxp_stats:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
        ax.set_title(title)
        return None, None
        
    # Draw horizontal boxplots
    bp = ax.bxp(
        bxp_stats,
        positions=positions,
        widths=0.4,
        vert=False,
        showmeans=False,
        showfliers=False,
        patch_artist=True
    )
    
    # Styling
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor('#2c3e50')
        patch.set_linewidth(1.0)
    for element in ['whiskers', 'caps']:
        for line in bp[element]:
            line.set_color('#2c3e50')
            line.set_linewidth(1.0)
    for line in bp['medians']:
        line.set_color('#2c3e50')
        line.set_linewidth(1.2)
        
    ax.set_title(title, pad=6, fontweight='bold')
    ax.set_yticks(range(1, len(model_order) + 1))
    ax.set_yticklabels(y_labels)
    ax.grid(axis='x', linestyle='--', alpha=0.3)
    
    # Clean up x-axis: fewer ticks
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    ax.tick_params(axis='both', which='major', labelsize=6.5, pad=2)
    
    min_val = min([stat['whislo'] for stat in bxp_stats])
    max_val = max([stat['whishi'] for stat in bxp_stats])
    return min_val, max_val

def plot_results(results):
    for feature_set, fs_data in results.items():
        # Setup similar to rq1 boxplots
        fig, axes = plt.subplots(1, 4, figsize=(10, 2), sharey=True)
        fig.suptitle(f"Results: {feature_set}", fontsize=11, fontweight='bold', y=1.05)
        
        min_max_list = []
        
        for i, dataset in enumerate(DATASETS):
            ax = axes[i]
            dataset_data = fs_data.get(dataset, {})
            
            is_ch = "cropharvest" in dataset
            title = dataset.replace("exp-", "")
            if is_ch:
                title += "\n(F1-Score)"
            else:
                title += "\n(R²)"
                
            min_v, max_v = plot_subplot(ax, dataset_data, title, is_ch)
            min_max_list.append((min_v, max_v, ax))
            
        # Compute global max span for this feature set, EXCLUDING cropharvest
        max_span = 0
        for i, (min_v, max_v, ax) in enumerate(min_max_list):
            if "cropharvest" in DATASETS[i]:
                continue
            if min_v is not None and max_v is not None:
                span = max_v - min_v
                if span > max_span:
                    max_span = span
                    
        padded_span = max_span * 1.1 if max_span > 0 else 1.0
        
        # Apply fixed span to enforce physical scale parity ONLY for R2 plots
        for i, (min_v, max_v, ax) in enumerate(min_max_list):
            if "cropharvest" in DATASETS[i]:
                continue
            if min_v is not None and max_v is not None:
                center = (min_v + max_v) / 2.0
                ax.set_xlim(center - padded_span / 2.0, center + padded_span / 2.0)
            
        plt.tight_layout(pad=0.8)
        plt.savefig(f"plot_{feature_set}.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved plot_{feature_set}.png")

if __name__ == "__main__":
    results = parse_results()
    plot_results(results)
