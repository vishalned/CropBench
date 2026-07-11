import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def clean_baseline_label(label):
    """Cleans baseline model names."""
    return label.split('.')[-1].replace('Baseline', '') + " (Best Baseline)"

def clean_cropfm_label(row):
    """Cleans CropFM model names from checkpoint and finetune method."""
    ckpt = row['pretrain_ckpt']
    method = row['finetune_method']
    
    # Simplify common names
    name = ckpt.replace('pretrain_run_', '').replace('_run', '').replace('_pretrain', '')
    name = name.replace('structured_masking', 'struct')
    
    return f"{name}\n({method})"

def plot_benchmarks_with_cropfm(baseline_csv, cropfm_csv, metric_cols, save_path, region=None, dataset_name=""):
    """
    Generates bar plots comparing the best baseline with all CropFM models.
    """
    if not os.path.exists(baseline_csv) or not os.path.exists(cropfm_csv):
        print(f"Skipping: Files not found for {dataset_name} {region or ''}")
        return

    # 1. Load and Prepare Data
    df_base = pd.read_csv(baseline_csv)
    df_cropfm = pd.read_csv(cropfm_csv)
    
    if region:
        df_cropfm = df_cropfm[df_cropfm['region'] == region].copy()
        display_title = f"{dataset_name} - {region}"
    else:
        display_title = dataset_name

    if df_cropfm.empty:
        print(f"No CropFM data for {display_title}")
        return

    # Find best baseline based on the first metric (primary)
    primary_metric = metric_cols[0]
    is_higher_better = any(m in primary_metric.lower() for m in ['r2', 'f1', 'accuracy', 'auroc'])
    
    if is_higher_better:
        best_idx = df_base[primary_metric].idxmax()
    else:
        best_idx = df_base[primary_metric].idxmin()
    
    best_baseline = df_base.loc[[best_idx]].copy()
    best_baseline['clean_label'] = best_baseline['model_target'].apply(clean_baseline_label)
    best_baseline['is_cropfm'] = False
    
    df_cropfm['clean_label'] = df_cropfm.apply(clean_cropfm_label, axis=1)
    df_cropfm['is_cropfm'] = True
    
    # Combine data
    df_plot = pd.concat([best_baseline, df_cropfm], ignore_index=True)
    
    # 2. Setup Plotting Style
    sns.set_theme(style="whitegrid", font_scale=1.1)
    fig, axes = plt.subplots(1, len(metric_cols), figsize=(7 * len(metric_cols), 6))
    if len(metric_cols) == 1: axes = [axes]
    
    # Colors: Blue for baseline, different palette for CropFM
    baseline_color = '#3498db'  # Strong Blue
    cropfm_colors = sns.color_palette("flare", n_colors=len(df_cropfm))
    palette = [baseline_color] + list(cropfm_colors)

    # 3. Iterate and Plot Metrics
    for i, (metric, ax) in enumerate(zip(metric_cols, axes)):
        std_col = metric.replace('_mean', '_std')
        
        # Determine benefit for THIS metric
        current_is_higher_better = any(m in metric.lower() for m in ['r2', 'f1', 'accuracy', 'auroc'])
        
        # Determine sorting: Best baseline first, then cropfm sorted by metric
        df_cropfm_sorted = df_cropfm.sort_values(metric, ascending=not current_is_higher_better)
        df_final = pd.concat([best_baseline, df_cropfm_sorted], ignore_index=True)
        
        # Create Bar Plot
        bars = ax.bar(df_final['clean_label'], 
                      df_final[metric], 
                      yerr=df_final[std_col] if std_col in df_final.columns else None, 
                      capsize=5, 
                      color=palette,
                      edgecolor='black', 
                      linewidth=1,
                      alpha=0.9)
        
        # Labels and Title
        clean_name = metric.replace('_mean', '').upper().replace('R2', '$R^2$')
        benefit = "Higher is better" if current_is_higher_better else "Lower is better"
        ax.set_title(f"{clean_name} Performance\n({benefit})", fontsize=15, fontweight='bold', pad=15)
        ax.set_ylabel(clean_name, fontsize=13)
        ax.tick_params(axis='x', labelsize=10, rotation=90)
        
        # Add values on top of bars
        for bar in bars:
            height = bar.get_height()
            # Position text above or below depending on metric type
            va = 'bottom' if current_is_higher_better else 'top'
            offset = 0.01 if current_is_higher_better else -0.01
            ax.text(bar.get_x() + bar.get_width()/2., height + offset,
                    f'{height:.3f}', ha='center', va=va, 
                    fontsize=9, fontweight='bold')

    plt.suptitle(f"Model Comparison: {display_title}", fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {save_path}")

# --- Execution ---

csv_paths = "/home/vnedungadi/CropBench/analysis/results_csv/"
plots_paths = "/home/vnedungadi/CropBench/analysis/plots/"

# CYBench Regions
cybench_regions = ['DE', 'RO', 'SN', 'US']
for reg in cybench_regions:
    plot_benchmarks_with_cropfm(
        baseline_csv=f"{csv_paths}baselines_cybench_{reg}.csv",
        cropfm_csv=f"{csv_paths}cropfm_cybench_all.csv",
        metric_cols=['r2_mean', 'rmse_mean'],
        save_path=f"{plots_paths}benchmarks_cybench_{reg}_full.png",
        region=reg,
        dataset_name="CYBench"
    )

# CropHarvest
plot_benchmarks_with_cropfm(
    baseline_csv=f"{csv_paths}baselines_cropharvest.csv",
    cropfm_csv=f"{csv_paths}cropfm_cropharvest.csv",
    metric_cols=['accuracy_mean', 'f1_score_mean', 'AUROC_mean'],
    save_path=f"{plots_paths}benchmarks_cropharvest_full.png",
    dataset_name="CropHarvest"
)

# Phenology
plot_benchmarks_with_cropfm(
    baseline_csv=f"{csv_paths}baselines_phenology.csv",
    cropfm_csv=f"{csv_paths}cropfm_phenology.csv",
    metric_cols=['mae_mean'],
    save_path=f"{plots_paths}benchmarks_phenology_full.png",
    dataset_name="Phenology"
)

