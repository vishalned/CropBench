import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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

# Curated, modern color palette matching baseline/cropfm colors
PALETTE = {
    'RandomForest': '#94a3b8',  # Sleek slate gray
    'LSTM': '#60a5fa',          # Modern soft blue
    'Transformer': '#34d399',   # Modern soft mint green
    'cropfm': '#f43f5e',        # Vibrant premium rose/red
}

def load_and_filter_csv(csv_path, metric, region=None):
    """Loads a result CSV, filters for subset_size=1.0, and extracts mean & std for targeted models."""
    if not os.path.exists(csv_path):
        print(f"Warning: File {csv_path} not found.")
        return {}
        
    df = pd.read_csv(csv_path)
    
    # Filter by region if CYBench
    if region is not None:
        df = df[df['region'] == region]
        
    # Filter subset_size == 1.0
    df['subset_size'] = pd.to_numeric(df['subset_size'], errors='coerce')
    df = df[df['subset_size'] == 1.0].copy()
    
    model_data = {}
    for _, row in df.iterrows():
        model_str = row['model_target']
        pretrain_ckpt = row.get('pretrain_ckpt')
        finetune_method = row.get('finetune_method')
        
        model_name = None
        if 'CropFMBackbonePooled' in model_str:
            if pretrain_ckpt == 'base_pretrain_run_global_depth2_emb128_structuredmasking' and finetune_method == 'rf':
                model_name = 'cropfm'
        else:
            name = model_str.split('.')[-1].replace('Baseline', '')
            if name in ['LSTM', 'Transformer', 'RandomForest']:
                model_name = name
                
        if model_name:
            model_data[model_name] = {
                'mean': row[f'{metric}_mean'],
                'std': row[f'{metric}_std']
            }
    return model_data

def plot_subplot(ax, model_data, title):
    """Plots horizontal box-and-whisker representations using pre-computed mean and std."""
    model_order = ['RandomForest', 'LSTM', 'Transformer', 'cropfm']
    y_labels = ['Random Forest', 'LSTM', 'Transformer', 'cropfm']
    
    bxp_stats = []
    positions = []
    colors = []
    
    for i, model in enumerate(model_order):
        if model not in model_data:
            continue
        stats = model_data[model]
        mean = stats['mean']
        std = stats['std']
        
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
        colors.append(PALETTE[model])
        
    if not bxp_stats:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
        ax.set_title(title)
        return
        
    # Draw horizontal boxplots from precomputed statistics
    bp = ax.bxp(
        bxp_stats,
        positions=positions,
        widths=0.4,
        vert=False,          # Horizontal boxplot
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
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=3))
    
    # Reduce size of x and y ticks
    ax.tick_params(axis='both', which='major', labelsize=6.5, pad=2)

def generate_rq1_plots():
    csv_dir = "/home/vnedungadi/CropBench/analysis/results_csv"
    save_path = "/home/vnedungadi/CropBench/analysis/plots/rq1_baselines_vs_cropfm.png"
    
    # Load and filter data for the 4 subplots
    print("Loading and filtering data from CSV files...")
    ch_data = load_and_filter_csv(f"{csv_dir}/low_data_all_seeds_cropharvest2.csv", 'f1_score')
    yde_data = load_and_filter_csv(f"{csv_dir}/low_data_all_seeds_cybench2.csv", 'r2', region='DE')
    yus_data = load_and_filter_csv(f"{csv_dir}/low_data_all_seeds_cybench2.csv", 'r2', region='US')
    phen_data = load_and_filter_csv(f"{csv_dir}/low_data_all_seeds_phenology2.csv", 'mae')
    
    # Set up subplots: 1 row, 4 columns, shared y-axis for cleaner presentation
    fig, axes = plt.subplots(1, 4, figsize=(8.5, 1.8), sharey=True)
    
    # Generate subplots
    plot_subplot(axes[0], ch_data, 'CropHarvest\n(F1-Score)')
    plot_subplot(axes[1], yde_data, 'Yield DE\n(R²)')
    plot_subplot(axes[2], yus_data, 'Yield US\n(R²)')
    plot_subplot(axes[3], phen_data, 'Phenology\n(MAE)')
    
    # Adjust layout
    plt.tight_layout(pad=0.8)
    
    # Save the figure
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Successfully generated and saved plot to: {save_path}")

if __name__ == '__main__':
    generate_rq1_plots()
