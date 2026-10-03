import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from collections import OrderedDict
import glob

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
})

# ── 0. Unified palette (matching tmp.py) ────────────────────────────────
SLATE_900 = "#0f172a"
SLATE_700 = "#334155"
SLATE_500 = "#64748b"
SLATE_400 = "#94a3b8"
SLATE_300 = "#cbd5e1"

OUTPUTS_DIR = "/home/vnedungadi/CropBench/outputs"
HAS_CROPFM_COMPARISON = {
    "exp-cropharvest", "exp-cybench_DE",
    "exp-cybench_SN", "exp-cybench_US", "exp-yieldsat"
}

# ── Task structural axes (Cleaned & Completed) ─────────────────────────
STRUCTURAL_AXES = OrderedDict([
    ("Spatial Unit", {
        "yield_de":    "Admin",
        "yield_us":    "Admin",
        "yield_sn":    "Admin",
        "yield_arg":   "Pixel",
        "phenology":   "Station",
        "crop_kenya":  "Field",
        "crop_france": "Parcel",
    }),
    ("Farming System", {
        "yield_de":    "Industrial",
        "yield_us":    "Industrial",
        "yield_sn":    "Smallholder",
        "yield_arg":   "Industrial",
        "phenology":   "Industrial",
        "crop_kenya":  "Smallholder",
        "crop_france": "Industrial",
    }),
    ("Split Design", {
        "yield_de":    "Temporal",
        "yield_us":    "Temporal",
        "yield_sn":    "Temporal",
        "yield_arg":   "Spatio-temp.",
        "phenology":   "Temporal",
        "crop_kenya":  "Spatial",
        "crop_france": "Spatial",
    }),
    ("Target Type", {
        "yield_de":    "Regression",
        "yield_us":    "Regression",
        "yield_sn":    "Regression",
        "yield_arg":   "Regression",
        "phenology":   "Regression",
        "crop_kenya":  "Binary Class.",
        "crop_france": "Multiclass Class.",
    }),
    ("Dataset Size", {
        "yield_de":    "N ≈ 3.4k",
        "yield_us":    "N ≈ 34.0k",
        "yield_sn":    "N ≈ 400",
        "yield_arg":   "N ≈ 1.27M",
        "phenology":   "N ≈ 28.3k",
        "crop_kenya":  "N ≈ 460",
        "crop_france": "N ≈ 608.5k",
    }),
])

# ── Data loading ───────────────────────────────────────────────────────

def get_metric(metrics, dataset_type):
    if dataset_type in ("cropharvest", "breizhcrop"):
        for k in ["test_f1_score", "test_f1score", "f1_score"]:
            if k in metrics: return metrics[k]
    elif dataset_type == "phenology":
        for k in ["test_mae", "mean_test_mae", "mean_mae", "mae"]:
            if k in metrics: return metrics[k]
    elif dataset_type == "cybench":
        return metrics.get("global_r2", None)
    elif dataset_type == "yieldsat":
        for k in ["test_r2", "global_r2", "r2"]:
            if k in metrics: return metrics[k]
    return None


def load_task_values(task):
    folder = task["folder"]
    dtype  = task["dtype"]
    constrained_fs = (
        "cropfm_comparison" if folder in HAS_CROPFM_COMPARISON
        else "all_features"
    )

    def g(*parts):
        return glob.glob(os.path.join(OUTPUTS_DIR, folder, *parts, "*", "metrics.json"))

    path_map = {
        "rf":          g("rf",         "all_features"),
        "lstm":        g("lstm",        "all_features"),
        "transformer": g("transformer", "all_features"),
        "galileo_rf":  g("galileo",     "FM_comparison", "rf"),
        "galileo_full":g("galileo",     "FM_comparison", "full"),
        "cropfm_rf":   g("cropfm",      constrained_fs,  "rf"),
        "cropfm_full": g("cropfm",      constrained_fs,  "full"),
        "tabpfn":      g("tabpfn",      "all_features"),
    }

    def mean_val(paths):
        vals = []
        for p in paths:
            if not p.split('/')[-2].isdigit():
                continue
            try:
                with open(p) as f:
                    d = json.load(f)
                v = get_metric(d.get("metrics", {}), dtype)
                if v is not None:
                    vals.append(float(v))
            except Exception:
                pass
        return float(np.mean(vals)) if vals else None

    result = {k: mean_val(paths) for k, paths in path_map.items()}
    for k, v in result.items():
        if v is None:
            raise ValueError(f"Missing {k} for '{task['name']}'")
    return result


def format_raw_val(val, _):
    return f"{val:.2f}"


# ── Cleaned Option B Taxonomy Panel (No background block shading) ────

def draw_taxonomy(ax, tasks_def, axes_def, sep_lines):
    n_rows   = len(axes_def)
    n_cols   = len(tasks_def)
    task_ids = [t["id"] for t in tasks_def]

    # Draw clean text without background rectangles to avoid colormap conflict
    for ri, (row_name, row_data) in enumerate(axes_def.items()):
        # Draw light horizontal guidelines between rows
        ax.axhline(ri - 0.5, color='#e2e8f0', linewidth=0.6, zorder=1)
        for ci, tid in enumerate(task_ids):
            val = row_data[tid]
            ax.text(ci, ri, val,
                    ha='center', va='center',
                    fontsize=7, color=SLATE_900, fontweight='normal', zorder=2)

    # Draw top and bottom boundary lines for the metadata table
    ax.axhline(-0.5, color=SLATE_400, linewidth=1.0)
    ax.axhline(n_rows - 0.5, color=SLATE_400, linewidth=1.0)

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)   # top-to-bottom

    # Row headers (left-aligned)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(list(axes_def.keys()), fontsize=8, fontweight='bold', color=SLATE_900, ha='right')

    # Column (task) headers on top
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([t["name"] for t in tasks_def],
                       fontsize=8.5, fontweight='bold', color=SLATE_900, ha='center')
    ax.xaxis.tick_top()

    # Disable borders
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(which='both', length=0)

    # Align column division rules with performance plot
    for x in sep_lines:
        ax.axvline(x, color='#cbd5e1', linewidth=0.8, linestyle='--')


# ── Main Script ────────────────────────────────────────────────────────

def main():
    tasks_def = [
        {"id":"yield_de",    "name":"CY-DE\nR²↑",  "folder":"exp-cybench_DE",  "dtype":"cybench",    "invert":False},
        {"id":"yield_us",    "name":"CY-US\nR²↑",  "folder":"exp-cybench_US",  "dtype":"cybench",    "invert":False},
        {"id":"yield_sn",    "name":"CY-SN\nR²↑",  "folder":"exp-cybench_SN",  "dtype":"cybench",    "invert":False},
        {"id":"yield_arg",   "name":"YS-AR\nR²↑",  "folder":"exp-yieldsat",    "dtype":"yieldsat",   "invert":False},
        {"id":"phenology",   "name":"PH-DE\nMAE↓", "folder":"exp-phenology",   "dtype":"phenology",  "invert":True},
        {"id":"crop_kenya",  "name":"CH-KE\nF1↑",  "folder":"exp-cropharvest", "dtype":"cropharvest","invert":False},
        {"id":"crop_france", "name":"BC-FR\nF1↑",  "folder":"exp-breizhcrop",  "dtype":"breizhcrop", "invert":False},
    ]
    models_def = [
        {"key":"rf",          "name":"RF"},
        {"key":"lstm",        "name":"LSTM"},
        {"key":"transformer", "name":"Transformer"},
        {"key":"tabpfn",      "name":"TabPFN"},
        {"key":"galileo_rf",  "name":"Galileo+RF"},
        {"key":"galileo_full","name":"Galileo FT"},
        {"key":"cropfm_rf",   "name":"CropFM+RF"},
        {"key":"cropfm_full", "name":"CropFM FT"},
    ]

    SEP_LINES = [2.5, 3.5, 4.5, 5.5]

    loaded_cols = []
    for t in tasks_def:
        vals = load_task_values(t)
        sv   = sorted(vals[m["key"]] for m in models_def)
        if t["invert"]:
            v_best, v_wo, v_wn = sv[0], sv[-1], sv[-2]
            v_worst = v_wn if abs(v_wo-v_wn) > 1.5*abs(v_wn-v_best) else v_wo
        else:
            v_best, v_wo, v_wn = sv[-1], sv[0], sv[1]
            v_worst = v_wn if abs(v_wn-v_wo) > 1.5*abs(v_best-v_wn) else v_wo
        v_range = abs(v_best - v_worst) or 1.0
        norm = {}
        for m in models_def:
            v = vals[m["key"]]
            p = (v_worst-v)/v_range if t["invert"] else (v-v_worst)/v_range
            norm[m["key"]] = max(0.0, min(1.0, p))
        c = t.copy()
        c["raw_vals"] = vals
        c["norm_vals"] = norm
        loaded_cols.append(c)

    n_mdl = len(models_def)
    n_col = len(tasks_def)
    n_tax = len(STRUCTURAL_AXES)

    data  = np.zeros((n_mdl, n_col))
    texts = []
    for ri, m in enumerate(models_def):
        row_t = []
        for ci, col in enumerate(loaded_cols):
            data[ri, ci] = col["norm_vals"][m["key"]]
            row_t.append(format_raw_val(col["raw_vals"][m["key"]], col["id"]))
        texts.append(row_t)

    # ── Horizontal Layout (Wider than Taller for perfect Page Fit) ──
    fig = plt.figure(figsize=(9.0, 4.8), facecolor='white')
    gs  = gridspec.GridSpec(
        2, 1,
        height_ratios=[n_tax, n_mdl],
        hspace=0.08,
    )
    ax_tax  = fig.add_subplot(gs[0])
    ax_heat = fig.add_subplot(gs[1])

    # ── Clean Taxonomy ─────────────────────────────────────────
    draw_taxonomy(ax_tax, tasks_def, STRUCTURAL_AXES, SEP_LINES)

    # ── Heatmap Panel ──────────────────────────────────────────
    cmap = LinearSegmentedColormap.from_list("hm", ["#ffffff", "#475569"])
    ax_heat.imshow(data, cmap=cmap, aspect="auto")
    ax_heat.set_xlim(-0.5, n_col - 0.5)

    for x in SEP_LINES:
        ax_heat.axvline(x, color="#cbd5e1", linewidth=0.8, linestyle='--')

    ax_heat.set_xticks([])
    ax_heat.set_yticks(range(n_mdl))
    ax_heat.set_yticklabels([m["name"] for m in models_def],
                             fontsize=8, fontweight='bold', color=SLATE_900, ha='right')

    for ri in range(n_mdl):
        for ci in range(n_col):
            p  = data[ri, ci]
            fc = "#ffffff" if p > 0.45 else "#0f172a"
            fw = 'bold' if p >= 0.98 else 'normal'
            ax_heat.text(ci, ri, texts[ri][ci],
                        ha="center", va="center",
                        color=fc, fontsize=8, fontweight=fw)

    ax_heat.set_xticks(np.arange(n_col) - 0.5, minor=True)
    ax_heat.set_yticks(np.arange(n_mdl) - 0.5, minor=True)
    ax_heat.grid(which="minor", color="#cbd5e1", linewidth=0.4)
    ax_heat.tick_params(which='both', length=0)

    # Connect the panels cleanly with a crisp top barrier
    ax_heat.spines['top'].set_visible(True)
    ax_heat.spines['top'].set_color('#475569')
    ax_heat.spines['top'].set_linewidth(1.2)
    for s in ['bottom', 'left', 'right']:
        ax_heat.spines[s].set_visible(False)

    # Margins adjusted for landscape orientation
    fig.subplots_adjust(left=0.18, right=0.98, top=0.88, bottom=0.03)

    plt.savefig("plot_combined_heatmap.png", dpi=300,
                bbox_inches='tight', facecolor='white')
    plt.savefig("plot_combined_heatmap.pdf", bbox_inches='tight', format='pdf')
    plt.close()
    print("Saved: plot_combined_heatmap.png / .pdf")


if __name__ == "__main__":
    main()