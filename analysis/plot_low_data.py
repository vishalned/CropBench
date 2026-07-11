import pandas as pd
import matplotlib.pyplot as plt
import os

# --- Configuration ---
DATASETS_CONFIG = [
    {
        'csv': "/home/vnedungadi/CropBench/analysis/results_csv/low_data_all_seeds_phenology_test2.csv",
        'save': "/home/vnedungadi/CropBench/analysis/plots/low_data_phenology_test2.png",
        'metric': "mae",
        'region': None
    },
    {
        'csv': "/home/vnedungadi/CropBench/analysis/results_csv/low_data_all_seeds_cropharvest_test2.csv",
        'save': "/home/vnedungadi/CropBench/analysis/plots/low_data_cropharvest_test2.png",
        'metric': "f1_score",
        'region': None
    },
    {
        'csv': "/home/vnedungadi/CropBench/analysis/results_csv/low_data_all_seeds_cybench_test2.csv",
        'save': "/home/vnedungadi/CropBench/analysis/plots/low_data_cybench_DE_test2.png",
        'metric': "r2",
        'region': "DE"
    },
    {
        'csv': "/home/vnedungadi/CropBench/analysis/results_csv/low_data_all_seeds_cybench_test2.csv",
        'save': "/home/vnedungadi/CropBench/analysis/plots/low_data_cybench_SN_test2.png",
        'metric': "r2",
        'region': "SN"
    },
    {
        'csv': "/home/vnedungadi/CropBench/analysis/results_csv/low_data_all_seeds_cybench_test2.csv",
        'save': "/home/vnedungadi/CropBench/analysis/plots/low_data_cybench_US_test2.png",
        'metric': "r2",
        'region': "US"
    }
]

# --- Style ---
plt.rcParams.update({
    'font.family': 'sans-serif',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Name mappings for pretrain checkpoints
CKPT_MAPPING = {
    # 'base_pretrain_run_global':               'global',
    # 'pretrain_run_global_structured_masking': 'global struct',
    # 'base_pretrain_run_2':                    'europe',
    # 'contrastive_run_2':                      'europe contrastive',
    # 'pretrain_run_europe_structured_masking': 'europe struct',
    # 'contrastive_run_clean_global': 'global contrastive',
    # 'contrastive_run_clean_global_depth2_emb128': 'global contrastive depth 2',
    # 'contrastive_run_clean_global_depth2_emb128_randommasking_softcontrastive_sigma5': 'global contrastive depth 2 softcontrastive',    
    # 'base_pretrain_run_global_depth2_emb128_randommasking': 'global depth 2 random masking',
    # 'base_pretrain_run_global_depth2_emb128_structuredmasking': 'global depth 2 structured masking',
    # 'contrastive_run_clean_global_depth2_emb128_randommasking_softcontrastive_sigma5_circular': 'global contrastive depth 2 softcontrastive circular',
    'base_pretrain_run_global_depth2_emb64': 'global depth 2 emb 64',

}

# Curated palette so checkpoints map consistently to the same colors
COLORS = {
    'cropfm-global':             '#e74c3c',  # Bold Red
    'cropfm-global struct':      '#e67e22',  # Orange
    'cropfm-europe contrastive': '#9b59b6',  # Purple
    'cropfm-global contrastive': '#4e79a7', #Blue
    'cropfm-global contrastive depth 2': '#76b6b2', #Teal
    'cropfm-global contrastive depth 2 softcontrastive': '#f28e2c', #Orange
    'cropfm-global depth 2 random masking': '#518F62', #Green
    'cropfm-global depth 2 structured masking': '#2D572C', # Dark Green
    'cropfm-global contrastive depth 2 softcontrastive circular': '#8C564B', #Brown
    'LSTM':                      '#2980b9',  # Blue
    'Transformer':               '#1abc9c',  # Teal/Cyan
    'RandomForest':              '#7f8c8d',  # Slate gray
}

MARKERS = {
    'cropfm-global':             'o',  # Circle
    'cropfm-global struct':      's',  # Square
    'cropfm-europe contrastive': 'D',  # Diamond
    'LSTM':                      '^',  # Triangle Up
    'Transformer':               'v',  # Triangle Down
    'RandomForest':              'p',  # Pentagon
}



def clean_model_name(row):
    model_str = row['model_target']
    # Check if cropfm model
    if 'CropFMBackbonePooled' in model_str:
        ckpt = row['pretrain_ckpt']
        mapped_ckpt = CKPT_MAPPING.get(ckpt, str(ckpt).replace('pretrain_run_', '')
                                                    .replace('_run', '')
                                                    .replace('_pretrain', '')
                                                    .replace('structured_masking', 'struct'))
        return f"cropfm-{mapped_ckpt}"
    else:
        return model_str.split('.')[-1].replace('Baseline', '')

def plot_subplot(ax, df_base, df_cfm, method_title, metric, is_left, unique_xs):
    # 1. Plot baseline models as thinner, dashed reference lines
    for model in ['LSTM', 'Transformer', 'RandomForest']:
        model_df = df_base[df_base['model_clean'] == model].sort_values('num_train_samples')
        if model_df.empty:
            continue
        
        x = model_df['num_train_samples'].values
        y_mean = model_df[f"{metric}_mean"].values
        y_std = model_df[f"{metric}_std"].values
        
        color = COLORS.get(model, '#7f8c8d')
        marker = MARKERS.get(model, 'o')
        
        ax.plot(x, y_mean, 
                label=model, 
                color=color, 
                marker=marker, 
                markersize=5, 
                linestyle='--', 
                linewidth=1.2,
                alpha=0.6,
                zorder=3)
        
        # Faint fill for baseline std deviation
        ax.fill_between(x, 
                        y_mean - y_std, 
                        y_mean + y_std, 
                        color=color, 
                        alpha=0.04,
                        zorder=2)

    # 2. Plot CropFM models as thick, solid lines
    for model in sorted(df_cfm['model_clean'].unique()):
        model_df = df_cfm[df_cfm['model_clean'] == model].sort_values('num_train_samples')
        if model_df.empty:
            continue
        
        x = model_df['num_train_samples'].values
        y_mean = model_df[f"{metric}_mean"].values
        y_std = model_df[f"{metric}_std"].values
        
        color = COLORS.get(model, '#34495e')
        marker = MARKERS.get(model, 'o')
        
        ax.plot(x, y_mean, 
                label=model, 
                color=color, 
                marker=marker, 
                markersize=6, 
                linestyle='-', 
                linewidth=2.0,
                alpha=0.9,
                zorder=5)
        
        # Fill for CropFM std deviation
        ax.fill_between(x, 
                        y_mean - y_std, 
                        y_mean + y_std, 
                        color=color, 
                        alpha=0.10,
                        zorder=4)

    # Axes configuration: Use a mathematical log scale
    ax.set_xscale('log')
    ax.minorticks_off()
    ax.set_xticks(unique_xs)
    ax.set_xticklabels([f"{int(val)}" for val in unique_xs])
    
    # Pad the x-axis limits logarithmically for visual breathing room
    if unique_xs:
        min_x = min(unique_xs)
        max_x = max(unique_xs)
        if min_x > 0 and max_x > min_x:
            span_ratio = (max_x / min_x) ** 0.05
            ax.set_xlim(min_x / span_ratio, max_x * span_ratio)
            
    ax.grid(axis='both', linestyle='--', alpha=0.3)
    ax.set_title(method_title, fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel("Number of Training Samples", fontsize=10, fontweight='semibold', labelpad=8)
    
    if is_left:
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=11, fontweight='semibold')

def plot_low_data_for_dataset(csv_path, save_path, metric, region=None):
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    # Load data
    df = pd.read_csv(csv_path)
    
    # Filter by region if cybench
    if region is not None:
        df = df[df['region'] == region]

    # Filter: keep baseline models, or cropfm models whose pretrain_ckpt is in CKPT_MAPPING
    is_cropfm = df['model_target'].str.contains('CropFMBackbonePooled', na=False)
    is_mapped = df['pretrain_ckpt'].isin(CKPT_MAPPING.keys())
    df = df[~is_cropfm | is_mapped]

    # Clean names
    df['model_clean'] = df.apply(clean_model_name, axis=1)
    
    # Split baselines and cropfm
    df_base = df[df['finetune_method'].isna() | (df['finetune_method'] == '')]
    df_cfm = df[df['model_clean'].str.startswith('cropfm-')]

    # Determine unique x values across all models to define shared ticks
    unique_xs = sorted(pd.concat([df_base['num_train_samples'], df_cfm['num_train_samples']]).unique())

    # Create figure with a single plot for RF vs Baselines
    fig, ax = plt.subplots(figsize=(7, 5.5))
    
    # Filter cropfm for Random Forest (RF)
    df_cfm_rf = df_cfm[df_cfm['finetune_method'] == 'rf']
    
    # Plot RF vs Baselines
    plot_subplot(ax, df_base, df_cfm_rf, "Random Forest (RF) vs Baselines", metric, is_left=True, unique_xs=unique_xs)
    
    # Figure title
    raw_dataset = df['dataset_target'].iloc[0] if not df.empty else "CropHarvest"
    dataset_title = raw_dataset.replace('Dataset', '')
    title_suffix = f" ({region})" if region is not None else ""
    fig.suptitle(f"{dataset_title}{title_suffix} - Low Data Regime", fontsize=14, fontweight='bold', y=0.96)

    # Collect handles and labels for the legend
    handles, labels = ax.get_legend_handles_labels()
                
    # Sort legend so baselines are first, then cropfm models
    sorted_legend = sorted(zip(handles, labels), key=lambda x: 1 if x[1].startswith('cropfm-') else 0)
    handles_sorted, labels_sorted = zip(*sorted_legend)
    
    # Unified horizontal legend below the plot
    fig.legend(handles_sorted, labels_sorted, loc='upper center', ncol=3, frameon=True,
               facecolor='white', edgecolor='#e2e8f0', fontsize=9.5, bbox_to_anchor=(0.5, 0.08))
    
    # Adjust margins for suptitle and bottom legend
    fig.subplots_adjust(top=0.85, bottom=0.20)
    
    # Save plot
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully to {save_path}")
    plt.close()

def plot_low_data():
    for config in DATASETS_CONFIG:
        print(f"Plotting low data performance for: {config['csv']}...")
        plot_low_data_for_dataset(config['csv'], config['save'], config['metric'], region=config['region'])

if __name__ == "__main__":
    plot_low_data()
