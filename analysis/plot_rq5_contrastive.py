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

# Curated, modern color palette matching the box plots
PALETTE = {
    'best_baseline': '#94a3b8',           # Sleek slate gray
    'cropfm_reconstruction': '#3b82f6',  # Modern blue
    'cropfm_infonce': '#10b981',         # Emerald green
    'cropfm_soft_contrastive': '#fb923c' # Soft orange
}

def load_rq5_data(csv_path, metric, region=None):
    """Loads a result CSV, filters for targeted models, and identifies the best baseline and CropFM contrastive configs."""
    if not os.path.exists(csv_path):
        print(f"Warning: File {csv_path} not found.")
        return {}
        
    df = pd.read_csv(csv_path)
    
    # Filter by region if CYBench
    if region is not None:
        df = df[df['region'] == region]
        
    raw_data = []
    for _, row in df.iterrows():
        model_str = row['model_target']
        pretrain_ckpt = row.get('pretrain_ckpt')
        finetune_method = row.get('finetune_method')
        sub_size_val = row['subset_size']
        
        try:
            sub_val = float(sub_size_val)
        except (ValueError, TypeError):
            continue
            
        x_pos = None
        if sub_val == 50.0:
            x_pos = 0
        elif sub_val == 100.0:
            x_pos = 1
        elif sub_val == 1.0:
            x_pos = 2
            
        if x_pos is None:
            continue
            
        mean_val = row[f'{metric}_mean']
        std_val = row[f'{metric}_std']
        
        # Categorize models
        category = None
        if 'CropFMBackbonePooled' in model_str:
            if finetune_method == 'rf':
                if pretrain_ckpt == 'base_pretrain_run_global_depth2_emb128_structuredmasking':
                    category = 'cropfm_reconstruction'
                elif pretrain_ckpt == 'contrastive_run_clean_global_depth2_emb128':
                    category = 'cropfm_infonce'
                elif pretrain_ckpt == 'contrastive_run_clean_global_depth2_emb128_randommasking_softcontrastive_sigma5':
                    category = 'cropfm_soft_contrastive'
        else:
            name = model_str.split('.')[-1].replace('Baseline', '')
            if name in ['LSTM', 'Transformer', 'RandomForest']:
                category = name
                
        if category:
            raw_data.append({
                'x': x_pos,
                'category': category,
                'mean': mean_val,
                'std': std_val
            })
            
    df_raw = pd.DataFrame(raw_data)
    if df_raw.empty:
        return {}
        
    model_data = {}
    
    # Extract CropFM configurations
    for model_cat in ['cropfm_reconstruction', 'cropfm_infonce', 'cropfm_soft_contrastive']:
        df_m = df_raw[df_raw['category'] == model_cat].sort_values('x')
        if not df_m.empty:
            model_data[model_cat] = df_m
            
    # Extract Best Baseline at each sample size
    baselines = ['LSTM', 'Transformer', 'RandomForest']
    best_baseline_rows = []
    is_lower_better = 'mae' in metric.lower() or 'rmse' in metric.lower()
    
    for x_pos in [0, 1, 2]:
        df_x = df_raw[(df_raw['category'].isin(baselines)) & (df_raw['x'] == x_pos)]
        if df_x.empty:
            continue
            
        # Determine the best baseline based on metric direction
        if is_lower_better:
            best_row = df_x.loc[df_x['mean'].idxmin()]
        else:
            best_row = df_x.loc[df_x['mean'].idxmax()]
            
        best_baseline_rows.append({
            'x': x_pos,
            'mean': best_row['mean'],
            'std': best_row['std']
        })
        
    if best_baseline_rows:
        model_data['best_baseline'] = pd.DataFrame(best_baseline_rows).sort_values('x')
        
    return model_data

def plot_line_subplot(ax, model_data, title):
    """Plots metric trends across 50, 100, and Full sizes for best baseline vs contrastive configs."""
    model_order = ['best_baseline', 'cropfm_reconstruction', 'cropfm_infonce', 'cropfm_soft_contrastive']
    model_display_names = {
        'best_baseline': 'Best Baseline',
        'cropfm_reconstruction': 'Reconstruction',
        'cropfm_infonce': '+ InfoNCE',
        'cropfm_soft_contrastive': '+ Soft Contrastive'
    }
    
    x_positions = [0, 1, 2]
    x_labels = ['50', '100', 'Full']
    
    has_any_data = False
    
    for model in model_order:
        if model not in model_data:
            continue
        df_model = model_data[model]
        xs = df_model['x'].values
        y_mean = df_model['mean'].values
        y_std = df_model['std'].values
        
        if len(xs) > 0:
            has_any_data = True
            
        color = PALETTE[model]
        
        # Format line representation
        if model.startswith('cropfm'):
            marker = 'o'
            if model == 'cropfm_reconstruction':
                marker = 's'
            elif model == 'cropfm_infonce':
                marker = 'd'
            elif model == 'cropfm_soft_contrastive':
                marker = '^'
                
            ax.plot(xs, y_mean, label=model_display_names[model], color=color,
                    marker=marker, markersize=3.0, linestyle='-', linewidth=1.5, alpha=0.95)
            ax.fill_between(xs, y_mean - y_std, y_mean + y_std, color=color, alpha=0.12)
        else:
            ax.plot(xs, y_mean, label=model_display_names[model], color=color,
                    marker='x', markersize=2.5, linestyle='--', linewidth=0.8, alpha=0.6)
            ax.fill_between(xs, y_mean - y_std, y_mean + y_std, color=color, alpha=0.04)
            
    if not has_any_data:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
        ax.set_title(title)
        return
        
    ax.set_xscale('linear')
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.2, 2.2)
            
    ax.set_title(title, pad=6, fontweight='bold')
    ax.grid(axis='both', linestyle='--', alpha=0.3)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3))
    ax.tick_params(axis='both', which='major', labelsize=6.5, pad=2)

def generate_rq5_plots():
    csv_dir = "/home/vnedungadi/CropBench/analysis/results_csv"
    save_path = "/home/vnedungadi/CropBench/analysis/plots/rq5_contrastive_ablation.png"
    
    # Load and filter data for the 4 subplots
    print("Loading and filtering contrastive ablation data from CSV files...")
    ch_data = load_rq5_data(f"{csv_dir}/low_data_all_seeds_cropharvest2.csv", 'f1_score')
    yde_data = load_rq5_data(f"{csv_dir}/low_data_all_seeds_cybench2.csv", 'r2', region='DE')
    yus_data = load_rq5_data(f"{csv_dir}/low_data_all_seeds_cybench2.csv", 'r2', region='US')
    phen_data = load_rq5_data(f"{csv_dir}/low_data_all_seeds_phenology2.csv", 'mae')
    
    # Set up subplots: 1 row, 4 columns
    fig, axes = plt.subplots(1, 4, figsize=(8.5, 2.2))
    
    # Generate subplots
    plot_line_subplot(axes[0], ch_data, 'CropHarvest\n(F1-Score)')
    plot_line_subplot(axes[1], yde_data, 'Yield DE\n(R²)')
    plot_line_subplot(axes[2], yus_data, 'Yield US\n(R²)')
    plot_line_subplot(axes[3], phen_data, 'Phenology\n(MAE)')
    
    # Add unified horizontal legend at the bottom of the figure
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=True,
               facecolor='white', edgecolor='#e2e8f0', fontsize=7.5, bbox_to_anchor=(0.5, 0.02))
               
    # Adjust subplot layout to leave room for the legend
    plt.subplots_adjust(bottom=0.28, top=0.82, wspace=0.35)
    
    # Save the figure
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Successfully generated and saved plot to: {save_path}")

if __name__ == '__main__':
    generate_rq5_plots()
