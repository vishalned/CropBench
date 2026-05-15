import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# --- Configuration ---
CSV_DIR = "/home/vnedungadi/CropBench/analysis/results_csv"
SAVE_DIR = "/home/vnedungadi/CropBench/analysis/plots"

# --- Style ---
plt.rcParams.update({
    'font.family': 'sans-serif',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
})

COLORS = {
    'baseline':        '#95a5a6',
    'cropfm_full':     '#e74c3c',
    'cropfm_rf':       '#2c3e50',
    'baseline_shade':  '#f5f6fa',
    'best_ref_line':   '#34495e',
}

# Offset between rf and full markers on the same y-row (in data units)
DUAL_OFFSET = 0

# --- Name mappings ---
CKPT_MAPPING = {
    'base_pretrain_run_global':               'global',
    'pretrain_run_global_structured_masking': 'global struct',
    'base_pretrain_run_2':                    'europe',
    'contrastive_run_2':                      'europe contrastive',
    'pretrain_run_europe_structured_masking': 'europe struct',
}

# Metrics to plot per dataset
DATASET_METRICS = {
    'cropharvest': ['f1_score_mean'],
    'phenology':   ['mae_mean'],
    'cybench':     ['r2_mean', 'rmse_mean'],
}

# Which metrics are "lower is better"
LOWER_IS_BETTER = {'mae_mean', 'rmse_mean', 'mse_mean'}


def clean_baseline_name(model_str):
    return model_str.split('.')[-1].replace('Baseline', '')


def clean_ckpt_name(raw):
    return CKPT_MAPPING.get(raw, raw.replace('pretrain_run_', '')
                                     .replace('_run', '')
                                     .replace('_pretrain', '')
                                     .replace('structured_masking', 'struct'))


# ---------------------------------------------------------------
def plot_dataset_results(dataset_name, metric, region=None):
    """
    Forest-plot style: horizontal error bars for every model.
    Baselines occupy the bottom rows (shaded band).
    CropFM models each occupy one row with two markers (rf above, full below).
    """
    std_col = metric.replace('_mean', '_std')
    lower_better = metric in LOWER_IS_BETTER

    # --- Load CSVs ---
    if dataset_name == 'cybench' and region:
        base_path  = os.path.join(CSV_DIR, f"baselines_cybench_{region}.csv")
        cfm_path   = os.path.join(CSV_DIR, "cropfm_cybench_all.csv")
    else:
        base_path  = os.path.join(CSV_DIR, f"baselines_{dataset_name}.csv")
        cfm_path   = os.path.join(CSV_DIR, f"cropfm_{dataset_name}.csv")

    if not os.path.exists(base_path) or not os.path.exists(cfm_path):
        print(f"Skipping {dataset_name} {region or ''}: files not found.")
        return

    df_base = pd.read_csv(base_path)
    df_cfm  = pd.read_csv(cfm_path)

    if dataset_name == 'cybench' and region:
        df_cfm = df_cfm[df_cfm['region'] == region].copy()

    if metric not in df_base.columns or metric not in df_cfm.columns:
        print(f"Metric {metric} not in columns for {dataset_name}. Skipping.")
        return

    # --- Prepare baselines ---
    df_base['label'] = df_base['model_target'].apply(clean_baseline_name)

    # Best baseline value (for reference line)
    best_base = df_base[metric].min() if lower_better else df_base[metric].max()

    # --- Prepare CropFM: pivot on finetune_method ---
    # Keep only the columns we need
    cfm_cols = ['pretrain_ckpt', 'finetune_method', metric, std_col]
    df_cfm_sub = df_cfm[cfm_cols].copy()
    df_cfm_sub['label'] = df_cfm_sub['pretrain_ckpt'].apply(clean_ckpt_name)

    # Sort CropFM rows by the 'full' variant performance
    full_order = (
        df_cfm_sub[df_cfm_sub['finetune_method'] == 'full']
        .sort_values(metric, ascending=not lower_better)['pretrain_ckpt'].tolist()
    )
    all_ckpts = full_order + [c for c in df_cfm_sub['pretrain_ckpt'].unique() if c not in full_order]

    # --- Build y-axis rows ---
    # Layout (bottom → top): baselines (shaded), gap, cropfm rows
    n_base = len(df_base)
    n_cfm  = len(all_ckpts)
    total_rows = n_base + 1 + n_cfm   # +1 for the gap row

    # y positions: baselines at 0..n_base-1, cropfm at n_base+1..top
    base_y = list(range(n_base))
    cfm_y  = list(range(n_base + 1, n_base + 1 + n_cfm))

    # --- Figure ---
    fig_h = max(5, 0.55 * total_rows + 2)
    fig, ax = plt.subplots(figsize=(8, fig_h))

    # Shade baseline region
    ax.axhspan(-0.5, n_base - 0.5, color=COLORS['baseline_shade'], zorder=0)

    # --- Plot baselines ---
    ytick_pos    = []
    ytick_labels = []

    for idx, (_, row) in enumerate(df_base.iterrows()):
        y     = base_y[idx]
        mean  = row[metric]
        std   = row[std_col] if std_col in row else 0.0

        ax.errorbar(mean, y,
                    xerr=std,
                    fmt='o',
                    color=COLORS['baseline'],
                    ecolor=COLORS['baseline'],
                    elinewidth=1.2,
                    capsize=3,
                    capthick=1.2,
                    markersize=6,
                    zorder=3)

        ytick_pos.append(y)
        ytick_labels.append(row['label'])

    # --- Plot CropFM (each checkpoint = one row, two markers offset) ---
    for i, ckpt in enumerate(all_ckpts):
        y_center = cfm_y[i]
        label    = clean_ckpt_name(ckpt)
        sub      = df_cfm_sub[df_cfm_sub['pretrain_ckpt'] == ckpt]

        for method, offset, color, marker, ms in [
            ('full', +DUAL_OFFSET, COLORS['cropfm_full'], 'o',  7),
            ('rf',   -DUAL_OFFSET, COLORS['cropfm_rf'],   's',  5),
        ]:
            row = sub[sub['finetune_method'] == method]
            if row.empty:
                continue
            mean = row[metric].values[0]
            std  = row[std_col].values[0] if std_col in row.columns else 0.0
            y    = y_center + offset

            ax.errorbar(mean, y,
                        xerr=std,
                        fmt=marker,
                        color=color,
                        ecolor=color,
                        elinewidth=1.2,
                        capsize=3,
                        capthick=1.2,
                        markersize=ms,
                        alpha=0.9,
                        zorder=4)

        # Draw a faint vertical bracket between rf and full on this row
        row_full = sub[sub['finetune_method'] == 'full']
        row_rf   = sub[sub['finetune_method'] == 'rf']
        if not row_full.empty and not row_rf.empty:
            ax.plot([row_full[metric].values[0], row_rf[metric].values[0]],
                    [y_center + DUAL_OFFSET, y_center - DUAL_OFFSET],
                    color='#bdc3c7', linewidth=0.8, zorder=2, alpha=0.6)

        ytick_pos.append(y_center)
        ytick_labels.append(label)

    # --- Best-baseline reference line ---
    ax.axvline(best_base, color=COLORS['best_ref_line'],
               linestyle='--', linewidth=0.8, alpha=0.4, zorder=1,
               label=f"Best baseline ({best_base:.3f})")

    # --- Axes formatting ---
    ax.set_yticks(ytick_pos)
    ax.set_yticklabels(ytick_labels, fontsize=8.5, color='#2c3e50')
    ax.tick_params(axis='x', labelsize=8, colors='#7f8c8d')
    ax.spines['bottom'].set_color('#bdc3c7')
    ax.grid(False)

    # Small, horizontal title
    ds_title = dataset_name.upper() + (f" ({region})" if region else "")
    metric_label = metric.replace('_mean', '').upper()
    ax.set_title(f"{ds_title}  ·  {metric_label}",
                 loc='left', fontsize=9, color='#7f8c8d', pad=10)

    # --- Legend ---
    legend_elements = [
        mpatches.Patch(facecolor=COLORS['baseline_shade'],
                       edgecolor='#bdc3c7', label='Baselines'),
        plt.Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=COLORS['cropfm_full'],
                   markersize=8, label='CropFM · Full'),
        plt.Line2D([0], [0], marker='s', color='w',
                   markerfacecolor=COLORS['cropfm_rf'],
                   markersize=6, label='CropFM · RF'),
        plt.Line2D([0], [0], linestyle='--', color=COLORS['best_ref_line'],
                   alpha=0.6, linewidth=1, label='Best baseline'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', bbox_to_anchor=(1.02, 0.15),
              frameon=False, fontsize=7.5, labelcolor='#555')

    plt.tight_layout()

    suffix = metric.replace('_mean', '')
    tag    = f"_{region}" if region else ""
    fname  = f"lollipop_{dataset_name}{tag}_{suffix}.png"
    out    = os.path.join(SAVE_DIR, fname)
    os.makedirs(SAVE_DIR, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved → {out}")
    plt.close()


# ---------------------------------------------------------------
if __name__ == "__main__":
    # CropHarvest — F1
    plot_dataset_results('cropharvest', 'f1_score_mean')

    # Phenology — MAE
    plot_dataset_results('phenology', 'mae_mean')

    # CYBench — R2 and RMSE per region
    for reg in ['DE', 'RO', 'SN', 'US']:
        plot_dataset_results('cybench', 'r2_mean',   region=reg)
        plot_dataset_results('cybench', 'rmse_mean', region=reg)
