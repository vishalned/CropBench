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

def load_rq6_data(csv_path, metric, region='SN'):
    """Loads CYBench CSV, filters for Senegal (SN), and formats data for 50, 100, and Full sizes."""
    if not os.path.exists(csv_path):
        print(f"Warning: File {csv_path} not found.")
        return {}
        
    df = pd.read_csv(csv_path)
    
    # Filter for Senegal
    df = df[df['region'] == region]
    
    model_data = {}
    for _, row in df.iterrows():
        model_str = row['model_target']
        pretrain_ckpt = row.get('pretrain_ckpt')
        finetune_method = row.get('finetune_method')
        
        model_name = None
        if 'CropFMBackbonePooled' in model_str:
            if pretrain_ckpt == 'pretrain_run_global_structured_masking' and finetune_method == 'rf':
                model_name = 'cropfm'
        else:
            name = model_str.split('.')[-1].replace('Baseline', '')
            if name in ['LSTM', 'Transformer', 'RandomForest']:
                model_name = name
                
        if model_name:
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
                x_pos = 2  # Full
                
            if x_pos is not None:
                if model_name not in model_data:
                    model_data[model_name] = []
                model_data[model_name].append({
                    'x': x_pos,
                    'mean': row[f'{metric}_mean'],
                    'std': row[f'{metric}_std']
                })
            
    # Convert lists to sorted DataFrames
    for model in list(model_data.keys()):
        model_df = pd.DataFrame(model_data[model]).sort_values('x')
        if not model_df.empty:
            model_data[model] = model_df
        else:
            del model_data[model]
        
    return model_data

def generate_rq6_plot():
    csv_path = "/home/vnedungadi/CropBench/analysis/results_csv/low_data_all_seeds_cybench2.csv"
    save_path = "/home/vnedungadi/CropBench/analysis/plots/rq6_senegal_extreme_case.png"
    
    print("Loading and filtering Senegal data...")
    model_data = load_rq6_data(csv_path, 'r2', region='SN')
    
    # Standalone plot
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    
    model_order = ['RandomForest', 'LSTM', 'Transformer', 'cropfm']
    model_display_names = {
        'RandomForest': 'Random Forest',
        'LSTM': 'LSTM',
        'Transformer': 'Transformer',
        'cropfm': 'cropfm'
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
        
        if model == 'cropfm':
            ax.plot(xs, y_mean, label=model_display_names[model], color=color,
                    marker='o', markersize=3.0, linestyle='-', linewidth=1.5, alpha=0.95)
            ax.fill_between(xs, y_mean - y_std, y_mean + y_std, color=color, alpha=0.12)
        else:
            ax.plot(xs, y_mean, label=model_display_names[model], color=color,
                    marker='^' if model == 'LSTM' else ('v' if model == 'Transformer' else 'p'),
                    markersize=2.5, linestyle='--', linewidth=0.8, alpha=0.6)
            ax.fill_between(xs, y_mean - y_std, y_mean + y_std, color=color, alpha=0.04)
            
    if not has_any_data:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
        ax.set_title("CYBench Yield SN (Senegal)")
        plt.close()
        return
        
    ax.set_xscale('linear')
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.2, 2.2)
    
    ax.set_title('CYBench Yield SN\n(Extreme Case)', pad=8, fontweight='bold')
    ax.set_ylabel('R²', fontsize=8.0)
    ax.grid(axis='both', linestyle='--', alpha=0.3)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3))
    ax.tick_params(axis='both', which='major', labelsize=6.5, pad=2)
    
    # Legend below plot
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True,
              facecolor='white', edgecolor='#e2e8f0', fontsize=7.5)
              
    # Save the figure
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Successfully generated and saved plot to: {save_path}")

if __name__ == '__main__':
    generate_rq6_plot()
