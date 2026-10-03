"""
Critical Difference (CD) diagram for comparing models across datasets,
following Demsar (2006): Friedman test + Nemenyi post-hoc test.

Input: a CSV with columns Model, Setting, <dataset1>, <dataset2>, ...
where each dataset cell is formatted as "mean ± std" (std is ignored here;
the test operates on the per-dataset mean, treating each dataset as one
paired observation across models -- this is the standard, no-rerun-needed
way to compare many models across many datasets from a results table).

Usage:
    python cd_diagram.py results.csv --out cd_diagram.png
"""

import argparse
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, rankdata

# ---------------------------------------------------------------------
# Config: which (Model, Setting) rows to KEEP, how to relabel them,
# and which metric direction each dataset column uses.
# ---------------------------------------------------------------------

# Rows to include, mapped to a clean display name.
# Excludes the cropfm_comparison rows for RF/LSTM/Transformer, per request.
KEEP_ROWS = {
    ("RF", "all_features"): "RF",
    ("LSTM", "all_features"): "LSTM",
    ("Transformer", "all_features"): "Transformer",
    ("TabPFN", "all_features"): "TabPFN",
    ("Galileo + RF", "FM_comparison"): "Galileo (Frozen)",
    ("Galileo FT", "FM_comparison"): "Galileo (FT)",
    ("CropFM + RF", "constrained"): "CropFM (Frozen)",
    ("CropFM FT", "constrained"): "CropFM (FT)",
}

# Datasets where LOWER is better (everything else assumed higher-is-better).
LOWER_IS_BETTER = {"Phenology (DE)"}

ALPHA = 0.05

# Studentized range statistic q_alpha (Demsar 2006, Table 5(b)) for alpha=0.05,
# indexed by number of models k. Used to compute the Nemenyi critical difference.
Q_ALPHA_005 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
    9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354,
    15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544,
}


def parse_mean(cell: str) -> float:
    """Extract the mean from a 'mean ± std' formatted string."""
    m = re.match(r"\s*(-?\d+\.?\d*)", str(cell))
    if not m:
        raise ValueError(f"Could not parse mean from cell: {cell!r}")
    return float(m.group(1))


def load_matrix(csv_path: str) -> pd.DataFrame:
    """Load the results CSV and build a (dataset x model) matrix of means,
    sign-adjusted so that for every dataset, HIGHER is always better."""
    raw = pd.read_csv(csv_path)
    dataset_cols = [c for c in raw.columns if c not in ("Model", "Setting")]

    rows = []
    for _, r in raw.iterrows():
        key = (r["Model"], r["Setting"])
        if key not in KEEP_ROWS:
            continue
        display_name = KEEP_ROWS[key]
        row = {"Model": display_name}
        for col in dataset_cols:
            val = parse_mean(r[col])
            if col in LOWER_IS_BETTER:
                val = -val  # flip sign so higher is always better downstream
            row[col] = val
        rows.append(row)

    if not rows:
        sys.exit("No matching (Model, Setting) rows found -- check KEEP_ROWS "
                  "against the actual values in your CSV.")

    df = pd.DataFrame(rows).set_index("Model")

    missing = [k for k in KEEP_ROWS.values() if k not in df.index]
    if missing:
        print(f"Warning: expected models not found in CSV: {missing}")

    # matrix: rows = datasets, columns = models (sign-adjusted, higher=better)
    return df.T


def compute_ranks(matrix: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset (row) ranks across models; rank 1 = best (highest value)."""
    # rankdata ranks ascending, so negate to make the largest value rank 1
    return matrix.apply(lambda row: rankdata(-row.values), axis=1, result_type="expand").set_axis(matrix.columns, axis=1)


def friedman_test(matrix: pd.DataFrame):
    """Run the Friedman test across all models. matrix: datasets x models,
    already sign-adjusted so higher = better."""
    samples = [matrix[col].values for col in matrix.columns]
    stat, p = friedmanchisquare(*samples)
    return stat, p


def nemenyi_cd(k: int, n: int, alpha: float = ALPHA) -> float:
    """Nemenyi critical difference for k models, n datasets."""
    if k not in Q_ALPHA_005:
        raise ValueError(f"No tabulated q_alpha for k={k} models; extend Q_ALPHA_005.")
    q_alpha = Q_ALPHA_005[k]
    return q_alpha * np.sqrt(k * (k + 1) / (6.0 * n))


def find_cliques(avg_ranks: pd.Series, cd: float):
    """Group models into cliques: maximal sets of models, ordered by rank,
    where the rank difference between the first and last member is <= cd."""
    order = avg_ranks.sort_values().index.tolist()
    ranks_sorted = avg_ranks.loc[order].values
    cliques = []
    i = 0
    n = len(order)
    while i < n:
        j = i
        while j + 1 < n and (ranks_sorted[j + 1] - ranks_sorted[i]) <= cd:
            j += 1
        if j > i:  # only meaningful cliques of size >= 2
            cliques.append(order[i:j + 1])
        i += 1
    # drop cliques fully contained in a larger clique
    maximal = []
    for c in cliques:
        if not any(set(c) < set(other) for other in cliques if other != c):
            maximal.append(c)
    # dedupe while preserving order
    seen = set()
    unique = []
    for c in maximal:
        key = tuple(c)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def plot_cd_diagram(avg_ranks: pd.Series, cd: float, k: int, n: int,
                     stat: float, p: float, out_path: str):
    order = avg_ranks.sort_values().index.tolist()  # best (lowest rank) first
    ranks_sorted = avg_ranks.loc[order]
    cliques = find_cliques(avg_ranks, cd)

    # Split into a "better half" (placed above the axis) and a "worse half"
    # (placed below). Each model gets its OWN vertical tier within its half,
    # so labels never share a row -- this is what prevents overlap even when
    # several models have very close average ranks.
    split_idx = (len(order) + 1) // 2
    top_group = order[:split_idx]     # better ranks -> above axis
    bottom_group = order[split_idx:]  # worse ranks -> below axis

    tier_step = 0.16
    n_top = len(top_group)
    n_bottom = len(bottom_group)

    axis_y = 0.0
    top_extent = 0.30 + tier_step * n_top
    bottom_extent = 0.30 + tier_step * n_bottom

    fig_height = 1.6 + 0.55 * max(n_top, n_bottom)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    lo, hi = 1, k
    pad = 0.6
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-bottom_extent - 0.15, top_extent + 0.25)
    ax.axis("off")

    # number line
    ax.plot([lo, hi], [axis_y, axis_y], color="black", lw=1.2, zorder=3)
    for r in range(lo, hi + 1):
        ax.plot([r, r], [axis_y - 0.015, axis_y + 0.015], color="black", lw=1.2, zorder=3)
        ax.text(r, axis_y + 0.04, str(r), ha="center", va="bottom", fontsize=9)

    def place_group(group, side):
        # side = +1 (above axis) or -1 (below axis)
        for i, model in enumerate(group):
            r = ranks_sorted[model]
            y_text = side * (0.18 + i * tier_step)
            y_connector_start = side * 0.02
            ax.plot([r, r], [y_connector_start, y_text], color="gray", lw=0.8, zorder=1)
            va = "bottom" if side > 0 else "top"
            ax.text(r, y_text, f"{model} ({r:.2f})", ha="center", va=va, fontsize=8.5, zorder=4)

    place_group(top_group, +1)
    place_group(bottom_group, -1)

    # clique bars: drawn just under the axis, stacked further down for
    # additional cliques, kept close to the axis so they don't collide
    # with the bottom staircase labels
    bar_y_start = -0.06
    bar_step = 0.05
    for i, clique in enumerate(cliques):
        rs = [ranks_sorted[m] for m in clique]
        y = bar_y_start - i * bar_step
        ax.plot([min(rs), max(rs)], [y, y], color="black", lw=2.5,
                solid_capstyle="butt", zorder=5)

    title = (
        f"Critical Difference Diagram  (Friedman $\\chi^2$={stat:.2f}, p={p:.4f};  "
        f"Nemenyi CD={cd:.2f}, k={k} models, n={n} datasets, $\\alpha$={ALPHA})"
    )
    if len(cliques) == 1 and set(cliques[0]) == set(order):
        title += "\n(All models fall in a single clique: pairwise differences are not significant at this n)"
    ax.set_title(title, fontsize=9, pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    pdf_name = out_path.split('.')[0]+'.pdf'
    fig.savefig(pdf_name, format='pdf')
    print(f"Saved CD diagram to {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to results CSV")
    parser.add_argument("--out", default="cd_diagram.png", help="Output image path")
    args = parser.parse_args()

    matrix = load_matrix(args.csv_path)  # datasets x models, higher=better
    k = matrix.shape[1]
    n = matrix.shape[0]

    print(f"Loaded matrix: {n} datasets x {k} models")
    print("Models:", list(matrix.columns))
    print("Datasets:", list(matrix.index))

    stat, p = friedman_test(matrix)
    print(f"\nFriedman test: chi2={stat:.4f}, p={p:.4f}")
    if p < ALPHA:
        print(f"  -> Reject H0 at alpha={ALPHA}: models are NOT all equivalent.")
    else:
        print(f"  -> Fail to reject H0 at alpha={ALPHA}: "
              f"no significant evidence models differ overall.")
        print("     (A CD diagram is still informative, but note the omnibus "
              "test itself was not significant.)")

    ranks = compute_ranks(matrix)
    avg_ranks = ranks.mean(axis=0)
    print("\nAverage ranks (1 = best):")
    print(avg_ranks.sort_values().to_string())

    cd = nemenyi_cd(k, n)
    print(f"\nNemenyi critical difference (alpha={ALPHA}): {cd:.3f}")
    print("Models whose average-rank difference exceeds this ARE "
          "significantly different; models within a clique are NOT.")

    cliques = find_cliques(avg_ranks, cd)
    print("\nCliques (statistically indistinguishable groups):")
    if not cliques:
        print("  Every pair of models is significantly different from every other.")
    else:
        for c in cliques:
            print("  -", " = ".join(c))

    plot_cd_diagram(avg_ranks, cd, k, n, stat, p, args.out)


if __name__ == "__main__":
    main()