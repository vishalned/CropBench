"""
export_latex_tables.py
----------------------
Generates publication-ready LaTeX tables from CropBench result CSVs.

  • CropHarvest  → F1-score  (columns: RF head | Full FT)
  • Phenology    → MAE       (columns: RF head | Full FT)
  • CYBench      → R² + RMSE (columns: R² RF | R² Full | RMSE RF | RMSE Full)
                   All four regions in one table, separated by \midrule.
"""

import os
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CSV_DIR  = "/home/vnedungadi/CropBench/analysis/results_csv"
SAVE_DIR = "/home/vnedungadi/CropBench/analysis/tables"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared name mappings
# ---------------------------------------------------------------------------
CKPT_MAPPING = {
    'base_pretrain_run_global':               'Global',
    'pretrain_run_global_structured_masking': 'Global Struct',
    'base_pretrain_run_2':                    'Europe',
    'contrastive_run_2':                      'Europe Contrastive',
    'pretrain_run_europe_structured_masking': 'Europe Struct',
}

LOWER_IS_BETTER = {'mae_mean', 'rmse_mean', 'mse_mean'}


def clean_baseline_name(model_str: str) -> str:
    return model_str.split('.')[-1].replace('Baseline', '').strip()


def clean_ckpt_name(raw: str) -> str:
    return CKPT_MAPPING.get(raw, raw)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fmt(mean: float, std: float, bold: bool = False) -> str:
    """Format a mean ± std cell, optionally bold."""
    inner = rf"{mean:.3f} \pm {std:.3f}"
    if bold:
        return rf"$\mathbf{{{inner}}}$"
    return rf"${inner}$"


def _best(series: pd.Series, lower_better: bool) -> float:
    """Return the best value in a Series (ignores NaN)."""
    return series.min() if lower_better else series.max()


# ---------------------------------------------------------------------------
# Table 1 – CropHarvest (F1) and Phenology (MAE)
#   Columns: RF Head | Full FT
# ---------------------------------------------------------------------------
def build_two_col_table(
    dataset: str,
    metric: str,
    caption: str,
    label: str,
    metric_header: str,
) -> str:
    """
    Single-metric table with two CropFM columns (RF head / Full FT).
    Baselines are shown spanning both data columns.
    """
    std_col      = metric.replace('_mean', '_std')
    lower_better = metric in LOWER_IS_BETTER

    base_path = os.path.join(CSV_DIR, f"baselines_{dataset}.csv")
    cfm_path  = os.path.join(CSV_DIR, f"cropfm_{dataset}.csv")
    df_base   = pd.read_csv(base_path)
    df_cfm    = pd.read_csv(cfm_path)

    # ---- find the global best for bolding --------------------------------
    base_vals = df_base[metric]
    rf_vals   = df_cfm[df_cfm['finetune_method'] == 'rf'][metric]
    ft_vals   = df_cfm[df_cfm['finetune_method'] == 'full'][metric]

    best_base = _best(base_vals, lower_better)
    best_rf   = _best(rf_vals,   lower_better)
    best_ft   = _best(ft_vals,   lower_better)

    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\begin{tabular}{lcc}")
    lines.append(r"\toprule")
    lines.append(
        rf"\textbf{{Model / Checkpoint}} & "
        rf"\textbf{{{metric_header} (RF Head)}} & "
        rf"\textbf{{{metric_header} (Full FT)}} \\"
    )
    lines.append(r"\midrule")

    # ---- Baseline block --------------------------------------------------
    lines.append(r"\multicolumn{3}{l}{\textit{Baselines}} \\")
    for _, row in df_base.iterrows():
        name = clean_baseline_name(row['model_target'])
        cell = _fmt(row[metric], row[std_col],
                    bold=(row[metric] == best_base))
        # baselines span both columns
        lines.append(rf"\quad {name} & \multicolumn{{2}}{{c}}{{{cell}}} \\")

    # ---- CropFM block ----------------------------------------------------
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{3}{l}{\textit{CropFM (Ours)}} \\")

    # Pivot so we have one row per checkpoint with rf + full values
    pivot = df_cfm.pivot(index='pretrain_ckpt',
                         columns='finetune_method',
                         values=[metric, std_col]).reset_index()
    pivot.columns = ['_'.join(c).strip('_') for c in pivot.columns]

    # Sort by 'full' performance
    sort_asc = lower_better
    pivot = pivot.sort_values(f'{metric}_full', ascending=sort_asc)

    for _, row in pivot.iterrows():
        name    = clean_ckpt_name(row['pretrain_ckpt'])
        rf_mean = row.get(f'{metric}_rf',   float('nan'))
        rf_std  = row.get(f'{std_col}_rf',  float('nan'))
        ft_mean = row.get(f'{metric}_full', float('nan'))
        ft_std  = row.get(f'{std_col}_full', float('nan'))

        rf_cell = _fmt(rf_mean, rf_std, bold=(rf_mean == best_rf)) \
                  if pd.notna(rf_mean) else r"\textemdash"
        ft_cell = _fmt(ft_mean, ft_std, bold=(ft_mean == best_ft)) \
                  if pd.notna(ft_mean) else r"\textemdash"

        lines.append(rf"\quad {name} & {rf_cell} & {ft_cell} \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Table 2 – CYBench (R² + RMSE, all four regions)
#   Columns: R² RF | R² Full | RMSE RF | RMSE Full
# ---------------------------------------------------------------------------
def build_cybench_table(
    regions: list,
    caption: str,
    label: str,
) -> str:
    cfm_path = os.path.join(CSV_DIR, "cropfm_cybench_all.csv")
    df_cfm_all = pd.read_csv(cfm_path)

    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    # 5 columns: model name + 4 data cols
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(
        r"\textbf{Model / Checkpoint} & "
        r"\textbf{$R^2$ (RF)} & \textbf{$R^2$ (Full)} & "
        r"\textbf{RMSE (RF)} & \textbf{RMSE (Full)} \\"
    )

    for reg in regions:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textbf{{{reg}}}}} \\")

        base_path = os.path.join(CSV_DIR, f"baselines_cybench_{reg}.csv")
        df_base   = pd.read_csv(base_path)
        df_cfm    = df_cfm_all[df_cfm_all['region'] == reg].copy()

        # Best values for bolding
        best_r2_base   = _best(df_base['r2_mean'],   lower_better=False)
        best_rmse_base = _best(df_base['rmse_mean'], lower_better=True)
        best_r2_rf     = _best(df_cfm[df_cfm['finetune_method']=='rf']['r2_mean'],   False)
        best_r2_ft     = _best(df_cfm[df_cfm['finetune_method']=='full']['r2_mean'],  False)
        best_rmse_rf   = _best(df_cfm[df_cfm['finetune_method']=='rf']['rmse_mean'],  True)
        best_rmse_ft   = _best(df_cfm[df_cfm['finetune_method']=='full']['rmse_mean'], True)

        # -- Baselines -------------------------------------------------------
        lines.append(r"\multicolumn{5}{l}{\quad\textit{Baselines}} \\")
        for _, row in df_base.iterrows():
            name      = clean_baseline_name(row['model_target'])
            r2_cell   = _fmt(row['r2_mean'],   row['r2_std'],
                             bold=(row['r2_mean']   == best_r2_base))
            rmse_cell = _fmt(row['rmse_mean'], row['rmse_std'],
                             bold=(row['rmse_mean'] == best_rmse_base))
            # Baselines span both RF/Full cols for each metric
            lines.append(
                rf"\quad {name} & "
                rf"\multicolumn{{2}}{{c}}{{{r2_cell}}} & "
                rf"\multicolumn{{2}}{{c}}{{{rmse_cell}}} \\"
            )

        # -- CropFM ----------------------------------------------------------
        lines.append(r"\multicolumn{5}{l}{\quad\textit{CropFM (Ours)}} \\")

        pivot = df_cfm.pivot(
            index='pretrain_ckpt', columns='finetune_method',
            values=['r2_mean', 'r2_std', 'rmse_mean', 'rmse_std']
        ).reset_index()
        pivot.columns = ['_'.join(c).strip('_') for c in pivot.columns]
        pivot = pivot.sort_values('r2_mean_full', ascending=False)

        for _, row in pivot.iterrows():
            name = clean_ckpt_name(row['pretrain_ckpt'])

            r2_rf_cell   = _fmt(row['r2_mean_rf'],   row['r2_std_rf'],
                                bold=(row['r2_mean_rf']   == best_r2_rf))
            r2_ft_cell   = _fmt(row['r2_mean_full'],  row['r2_std_full'],
                                bold=(row['r2_mean_full']  == best_r2_ft))
            rmse_rf_cell = _fmt(row['rmse_mean_rf'],  row['rmse_std_rf'],
                                bold=(row['rmse_mean_rf']  == best_rmse_rf))
            rmse_ft_cell = _fmt(row['rmse_mean_full'], row['rmse_std_full'],
                                bold=(row['rmse_mean_full'] == best_rmse_ft))

            lines.append(
                rf"\quad {name} & "
                rf"{r2_rf_cell} & {r2_ft_cell} & "
                rf"{rmse_rf_cell} & {rmse_ft_cell} \\"
            )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def write_tex(content: str, filename: str):
    path = os.path.join(SAVE_DIR, filename)
    with open(path, 'w') as f:
        f.write(content)
    print(f"Saved → {path}")


if __name__ == "__main__":

    # ---- CropHarvest -------------------------------------------------------
    tex = build_two_col_table(
        dataset       = 'cropharvest',
        metric        = 'f1_score_mean',
        caption       = (r"CropHarvest Downstream Benchmark Results "
                         r"($F_1$-Score $\pm$ SD) across 5 seeds."),
        label         = 'tab:cropharvest',
        metric_header = r"$F_1$",
    )
    write_tex(tex, 'table_cropharvest.tex')

    # ---- Phenology ---------------------------------------------------------
    tex = build_two_col_table(
        dataset       = 'phenology',
        metric        = 'mae_mean',
        caption       = (r"Phenology Downstream Benchmark Results "
                         r"(MAE $\pm$ SD) across 5 seeds. Lower is better ($\downarrow$)."),
        label         = 'tab:phenology',
        metric_header = r"MAE",
    )
    write_tex(tex, 'table_phenology.tex')

    # ---- CYBench (all regions) --------------------------------------------
    tex = build_cybench_table(
        regions = ['DE', 'RO', 'SN', 'US'],
        caption = (r"CYBench Yield Forecasting Results ($R^2 \pm$ SD / RMSE $\pm$ SD) "
                   r"across 5 seeds. Higher $R^2$ is better ($\uparrow$); "
                   r"lower RMSE is better ($\downarrow$)."),
        label   = 'tab:cybench',
    )
    write_tex(tex, 'table_cybench.tex')
