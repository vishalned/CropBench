import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_model_benchmarks(csv_path, metric_cols, model_col='model_target', save_path='benchmarks.png'):
    """
    Generates clean bar plots with error bars from a CSV.
    
    Args:
        csv_path (str): Path to the CSV file.
        metric_cols (list): List of 'mean' columns (e.g., ['r2_mean', 'rmse_mean']).
        model_col (str): Column name containing model identifiers.
        save_path (str): Name of the file to save.
    """
    # 1. Setup Data
    df = pd.read_csv(csv_path)
    
    # Clean names (e.g., "cropbench.models.LSTMBaseline" -> "LSTM")
    df['clean_label'] = df[model_col].str.split('.').str[-1].str.replace('Baseline', '', case=False)
    
    # 2. Setup Plotting Style
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, len(metric_cols), figsize=(6 * len(metric_cols), 5))
    
    # Simple color palette: sky blue for r2, coral for errors
    colors = ['#5DADE2', '#E67E22', '#52BE80', '#AF7AC5'] 
    
    # Ensure axes is iterable even for one plot
    if len(metric_cols) == 1: axes = [axes]
    
    # 3. Iterate and Plot
    for i, (metric, ax) in enumerate(zip(metric_cols, axes)):
        std_col = metric.replace('_mean', '_std')
        
        # Determine sorting: Higher is better for R2, Lower is better for errors
        is_higher_better = 'r2' in metric.lower() or 'f1' in metric.lower() or 'accuracy' in metric.lower()
        df_sorted = df.sort_values(metric, ascending=not is_higher_better)
        
        # Create Bar Plot
        ax.bar(df_sorted['clean_label'], 
               df_sorted[metric], 
               yerr=df_sorted[std_col] if std_col in df.columns else None, 
               capsize=6, 
               color=colors[i % len(colors)], 
               edgecolor='black', 
               alpha=0.85)
        
        # Labels and Title
        clean_title = metric.replace('_mean', '').upper().replace('R2', '$R^2$')
        benefit = "Higher is better" if is_higher_better else "Lower is better"
        ax.set_title(f"{clean_title} Performance\n({benefit})", fontsize=14, fontweight='bold')
        ax.set_ylabel(clean_title, fontsize=12)
        ax.tick_params(axis='x', rotation=30)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to {save_path}")

# Example usage:
# plot_model_benchmarks('baselines_cybench.csv', ['r2_mean', 'rmse_mean'])


csv_paths = "/home/vnedungadi/CropBench/analysis/results_csv/"

# plot_model_benchmarks(
#     csv_paths + 'baselines_cybench_US.csv',
#     ['r2_mean', 'rmse_mean'], 
#     model_col='model_target', 
#     save_path='benchmarks_cybench_US.png')
    
plot_model_benchmarks(
    csv_paths + 'baselines_phenology_weekly.csv',
    ['mae_mean'], 
    model_col='model_target', 
    save_path='benchmarks_phenology_weekly.png')

# plot_model_benchmarks(
#     csv_paths + 'baselines_cropharvest.csv',
#     ['accuracy_mean', 'f1_score_mean'], 
#     model_col='model_target', 
#     save_path='benchmarks_cropharvest.png')

# plot_model_benchmarks(
#     csv_paths + 'baselines_breizhcrop.csv',
#     ['accuracy_mean', 'f1_score_mean'], 
#     model_col='model_target', 
#     save_path='benchmarks_breizhcrop.png')