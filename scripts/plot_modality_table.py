import os
import json
import numpy as np
from collections import defaultdict
import glob

OUTPUTS_DIR = "/home/vnedungadi/CropBench/outputs"
HAS_CROPFM_COMPARISON = {"exp-cropharvest", "exp-cybench_DE", "exp-cybench_SN", "exp-cybench_US", "exp-yieldsat"}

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
    dtype = task["dtype"]
    constrained_fs = "cropfm_comparison" if folder in HAS_CROPFM_COMPARISON else "all_features"

    rf_all_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "rf", "all_features", "*", "metrics.json"))
    lstm_all_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "lstm", "all_features", "*", "metrics.json"))
    trans_all_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "transformer", "all_features", "*", "metrics.json"))
    galileo_rf_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "galileo", "FM_comparison", "rf", "*", "metrics.json"))
    galileo_full_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "galileo", "FM_comparison", "full", "*", "metrics.json"))
    cropfm_rf_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "cropfm", constrained_fs, "rf", "*", "metrics.json"))
    cropfm_full_paths = glob.glob(os.path.join(OUTPUTS_DIR, folder, "cropfm", constrained_fs, "full", "*", "metrics.json"))

    def get_mean_value(paths):
        vals = []
        for p in paths:
            parts = p.split('/')
            if not parts[-2].isdigit():
                continue
            try:
                with open(p) as f:
                    d = json.load(f)
                val = get_metric(d.get("metrics", {}), dtype)
                if val is not None:
                    vals.append(float(val))
            except Exception:
                pass
        return float(np.mean(vals)) if vals else None

    # Load each model's values
    val_rf = get_mean_value(rf_all_paths)
    val_lstm = get_mean_value(lstm_all_paths)
    val_trans = get_mean_value(trans_all_paths)
    val_gal_rf = get_mean_value(galileo_rf_paths)
    val_gal_full = get_mean_value(galileo_full_paths)
    val_cfm_rf = get_mean_value(cropfm_rf_paths)
    val_cfm_full = get_mean_value(cropfm_full_paths)

    # Fail loudly if any is missing
    if val_rf is None: raise ValueError(f"Missing RF for '{task['name']}'")
    if val_lstm is None: raise ValueError(f"Missing LSTM for '{task['name']}'")
    if val_trans is None: raise ValueError(f"Missing Transformer for '{task['name']}'")
    if val_gal_rf is None: raise ValueError(f"Missing Galileo + RF for '{task['name']}'")
    if val_gal_full is None: raise ValueError(f"Missing Galileo (finetuned) for '{task['name']}'")
    if val_cfm_rf is None: raise ValueError(f"Missing CropFM + RF for '{task['name']}'")
    if val_cfm_full is None: raise ValueError(f"Missing CropFM (finetuned) for '{task['name']}'")

    return {
        "rf": val_rf,
        "lstm": val_lstm,
        "transformer": val_trans,
        "galileo_rf": val_gal_rf,
        "galileo_full": val_gal_full,
        "cropfm_rf": val_cfm_rf,
        "cropfm_full": val_cfm_full,
    }

def get_cell_bg_color(p):
    p = max(0.0, min(1.0, p))
    # Interpolate between rgb(230, 241, 251) and rgb(10, 44, 83)
    r = int(230 + p * (10 - 230))
    g = int(241 + p * (44 - 241))
    b = int(251 + p * (83 - 251))
    return f"rgb({r}, {g}, {b})"

def get_cell_text_color(p):
    if p > 0.55:
        return "#ffffff"
    else:
        return "#042C53"

def format_raw_val(val, task_id):
    if task_id == "phenology":
        return f"{val:.2f}"
    return f"{val:.3f}"

def main():
    # Columns in order:
    # 1. Crop type · Kenya (F1 ↑)
    # 2. Crop type · France (F1 ↑)
    # 3. Yield · Germany (R² ↑)
    # 4. Yield · US (R² ↑)
    # 5. Phenology · Germany (MAE ↓)
    # 6. Yield · Argentina (R² ↑)
    tasks_def = [
        {
            "id": "crop_kenya",
            "name_line1": "Crop type",
            "name_line2": "Kenya",
            "name_line3": "F1 &uarr;",
            "folder": "exp-cropharvest",
            "dtype": "cropharvest",
            "invert": False,
            # Taxonomy characteristics
            "spatial": "Field", "spatial_bg": "#F5C4B3", "spatial_color": "#993C1D",
            "farming": "Smallholder", "farming_bg": "#9FE1CB", "farming_color": "#0f766e",
            "modality": "Single (S2)", "modality_bg": "#E6F1FB", "modality_color": "#042C53",
            "split": "Random", "split_bg": "#EEEDFE", "split_color": "#4c1d95"
        },
        {
            "id": "crop_france",
            "name_line1": "Crop type",
            "name_line2": "France",
            "name_line3": "F1 &uarr;",
            "folder": "exp-breizhcrop",
            "dtype": "breizhcrop",
            "invert": False,
            # Taxonomy characteristics
            "spatial": "Parcel", "spatial_bg": "#F5C4B3", "spatial_color": "#993C1D",
            "farming": "Industrial", "farming_bg": "#D3D1C7", "farming_color": "#374151",
            "modality": "Single (S2)", "modality_bg": "#E6F1FB", "modality_color": "#042C53",
            "split": "Geo.", "split_bg": "#EAF3DE", "split_color": "#14532d"
        },
        {
            "id": "yield_de",
            "name_line1": "Yield",
            "name_line2": "Germany",
            "name_line3": "R&sup2; &uarr;",
            "folder": "exp-cybench_DE",
            "dtype": "cybench",
            "invert": False,
            # Taxonomy characteristics
            "spatial": "Admin", "spatial_bg": "#993C1D", "spatial_color": "#ffffff",
            "farming": "Industrial", "farming_bg": "#D3D1C7", "farming_color": "#374151",
            "modality": "Partial", "modality_bg": "#85B7EB", "modality_color": "#ffffff",
            "split": "Temporal", "split_bg": "#FAEEDA", "split_color": "#92400e"
        },
        {
            "id": "yield_us",
            "name_line1": "Yield",
            "name_line2": "US",
            "name_line3": "R&sup2; &uarr;",
            "folder": "exp-cybench_US",
            "dtype": "cybench",
            "invert": False,
            # Taxonomy characteristics
            "spatial": "Admin", "spatial_bg": "#993C1D", "spatial_color": "#ffffff",
            "farming": "Industrial", "farming_bg": "#D3D1C7", "farming_color": "#374151",
            "modality": "Partial", "modality_bg": "#85B7EB", "modality_color": "#ffffff",
            "split": "Temporal", "split_bg": "#FAEEDA", "split_color": "#92400e"
        },
        {
            "id": "yield_sn",
            "name_line1": "Yield",
            "name_line2": "Senegal",
            "name_line3": "R&sup2; &uarr;",
            "folder": "exp-cybench_SN",
            "dtype": "cybench",
            "invert": False,
            # Taxonomy characteristics
            "spatial": "Admin", "spatial_bg": "#993C1D", "spatial_color": "#ffffff",
            "farming": "Smallholder", "farming_bg": "#9FE1CB", "farming_color": "#0f766e",
            "modality": "Partial", "modality_bg": "#85B7EB", "modality_color": "#ffffff",
            "split": "Temporal", "split_bg": "#FAEEDA", "split_color": "#92400e"
        },
        {
            "id": "phenology",
            "name_line1": "Phenology",
            "name_line2": "Germany",
            "name_line3": "MAE &darr;",
            "folder": "exp-phenology",
            "dtype": "phenology",
            "invert": True,
            # Taxonomy characteristics
            "spatial": "Station", "spatial_bg": "#D85A30", "spatial_color": "#ffffff",
            "farming": "Industrial", "farming_bg": "#D3D1C7", "farming_color": "#374151",
            "modality": "Single (T&deg;)", "modality_bg": "#E6F1FB", "modality_color": "#042C53",
            "split": "Temporal", "split_bg": "#FAEEDA", "split_color": "#92400e"
        },
        {
            "id": "yield_arg",
            "name_line1": "Yield",
            "name_line2": "Argentina",
            "name_line3": "R&sup2; &uarr;",
            "folder": "exp-yieldsat",
            "dtype": "yieldsat",
            "invert": False,
            # Taxonomy characteristics
            "spatial": "Pixel", "spatial_bg": "#FAECE7", "spatial_color": "#993C1D",
            "farming": "Industrial", "farming_bg": "#D3D1C7", "farming_color": "#374151",
            "modality": "Full match", "modality_bg": "#042C53", "modality_color": "#ffffff",
            "split": "Spat+Tmp", "split_bg": "#FAC775", "split_color": "#78350f"
        },
    ]

    # Models in strict heatmap order
    models_def = [
        {"key": "rf", "name": "RF", "distinguished": False},
        {"key": "lstm", "name": "LSTM", "distinguished": False},
        {"key": "transformer", "name": "Transformer", "distinguished": False},
        {"key": "galileo_rf", "name": "Galileo + RF", "distinguished": False},
        {"key": "galileo_full", "name": "Galileo (finetuned)", "distinguished": False},
        {"key": "cropfm_rf", "name": "CropFM + RF", "distinguished": True},
        {"key": "cropfm_full", "name": "CropFM (finetuned)", "distinguished": True},
    ]

    # Load results
    loaded_cols = []
    for t in tasks_def:
        vals = load_task_values(t)
        
        # Calculate normalization limits per task (per column)
        numeric_vals = [vals[m["key"]] for m in models_def]
        
        # Best and worst metrics
        if t["invert"]:
            v_best = min(numeric_vals)
            v_worst = max(numeric_vals)
        else:
            v_best = max(numeric_vals)
            v_worst = min(numeric_vals)
            
        v_range = abs(v_best - v_worst) if v_best != v_worst else 1.0
        
        # Normalization normalized values
        normalized_vals = {}
        for m in models_def:
            v = vals[m["key"]]
            if t["invert"]:
                p = (v_worst - v) / v_range
            else:
                p = (v - v_worst) / v_range
            normalized_vals[m["key"]] = p
            
        col_data = t.copy()
        col_data["raw_vals"] = vals
        col_data["norm_vals"] = normalized_vals
        loaded_cols.append(col_data)

    # HTML table generation
    html = []
    html.append("<!DOCTYPE html>\n<html>\n<head>\n<meta charset=\"utf-8\">\n<title>Modality gap taxonomy and performance heatmap</title>\n<style>")
    html.append("body { font-family: sans-serif; display: flex; flex-direction: column; align-items: center; padding: 20px; background-color: white; }")
    html.append("table { table-layout: fixed; width: 970px; border-collapse: collapse; border: 0.5px solid #cbd5e1; }")
    html.append("th, td { font-size: 10pt; text-align: center; vertical-align: middle; border: 0.5px solid #cbd5e1; box-sizing: border-box; }")
    html.append("</style>\n</head>\n<body>")

    # Start Table
    html.append("<table>")
    
    # Colgroup for widths
    html.append("  <colgroup>")
    html.append("    <col style=\"width: 130px;\">")
    for _ in range(len(loaded_cols)):
        html.append("    <col style=\"width: 120px;\">")
    html.append("  </colgroup>")

    # Thead Task column headers
    html.append("  <thead>")
    html.append("    <tr style=\"border-bottom: 1.5px solid #cbd5e1;\">")
    html.append("      <th style=\"border: none; background-color: transparent;\"></th>")
    for col in loaded_cols:
        html.append(f"      <th style=\"padding: 8px; font-weight: normal;\">")
        html.append(f"        <div style=\"font-size: 11pt; font-weight: 500; color: #111827; line-height: 1.3;\">{col['name_line1']}</div>")
        html.append(f"        <div style=\"font-size: 11pt; font-weight: 400; color: #4b5563; line-height: 1.3;\">{col['name_line2']}</div>")
        html.append(f"        <div style=\"font-size: 9pt; color: #9ca3af; line-height: 1.3;\">{col['name_line3']}</div>")
        html.append(f"      </th>")
    html.append("    </tr>")
    html.append("  </thead>")

    # Body
    html.append("  <tbody>")
    
    # 1. Section Header: Task characteristics
    html.append("    <tr style=\"background-color: #f8fafc; border-top: 1px solid #cbd5e1; border-bottom: 1px solid #cbd5e1;\">")
    html.append(f"      <td colspan=\"{len(loaded_cols) + 1}\" style=\"font-size: 10pt; font-weight: 600; text-transform: uppercase; color: #64748b; padding: 6px 12px; text-align: left; letter-spacing: 0.05em; border-left: none; border-right: none;\">Task characteristics</td>")
    html.append("    </tr>")

    # Taxonomy row helper
    def add_taxonomy_row(label, key):
        html.append(f"    <tr style=\"height: 30px;\">")
        html.append(f"      <td style=\"font-weight: 500; color: #374151; padding: 4px 8px; text-align: left;\">{label}</td>")
        for col in loaded_cols:
            val = col[key]
            bg = col[f"{key}_bg"]
            color = col[f"{key}_color"]
            html.append(f"      <td style=\"background-color: {bg}; color: {color}; font-size: 10pt; font-weight: normal;\">{val}</td>")
        html.append("    </tr>")

    add_taxonomy_row("Spatial unit", "spatial")
    add_taxonomy_row("Farming system", "farming")
    add_taxonomy_row("Split design", "split")

    # 2. Section Header: Model performance
    html.append("    <tr style=\"background-color: #f8fafc; border-top: 1px solid #cbd5e1; border-bottom: 1px solid #cbd5e1;\">")
    html.append(f"      <td colspan=\"{len(loaded_cols) + 1}\" style=\"font-size: 10pt; font-weight: 600; text-transform: uppercase; color: #64748b; padding: 6px 12px; text-align: left; letter-spacing: 0.05em; border-left: none; border-right: none;\">Model performance · normalized per task</td>")
    html.append("    </tr>")

    # Heatmap rows
    for m in models_def:
        m_key = m["key"]
        
        # Determine label cell style
        td_label_style = "padding: 6px 8px; text-align: left; font-size: 10pt; "
        if m["distinguished"]:
            td_label_style += "font-weight: 500; color: #111827; background-color: #f1f5f9;"
        else:
            td_label_style += "font-weight: normal; color: #374151;"
            
        html.append(f"    <tr style=\"height: 34px;\">")
        html.append(f"      <td style=\"{td_label_style}\">{m['name']}</td>")
        
        for col in loaded_cols:
            raw_v = col["raw_vals"][m_key]
            p = col["norm_vals"][m_key]
            
            bg_color = get_cell_bg_color(p)
            text_color = get_cell_text_color(p)
            
            style = f"background-color: {bg_color}; color: {text_color}; font-size: 10pt;"
            if m["distinguished"]:
                style += " font-weight: 500;"
            else:
                style += " font-weight: normal;"
                
            raw_text = format_raw_val(raw_v, col["id"])
            
            # Check for best model (normalized value >= 0.98)
            if p >= 0.98:
                style += " box-shadow: inset 0 0 0 2px #185FA5; font-weight: 500;"
                raw_text = f"&#9733; {raw_text}"
                
            html.append(f"      <td style=\"{style}\">{raw_text}</td>")
        html.append("    </tr>")

    html.append("  </tbody>")
    html.append("</table>")

    # Legend
    html.append("<div style=\"display: flex; justify-content: center; gap: 28px; font-family: sans-serif; font-size: 11pt; color: #4b5563; margin-top: 20px; margin-bottom: 8px; align-items: center;\">")
    html.append("  <div style=\"display: flex; align-items: center; gap: 6px;\">")
    html.append("    <span style=\"display: inline-block; width: 12px; height: 12px; background-color: rgb(230, 241, 251); border: 0.5px solid #cbd5e1;\"></span>")
    html.append("    <span>Low performance</span>")
    html.append("  </div>")
    html.append("  <div style=\"display: flex; align-items: center; gap: 6px;\">")
    html.append("    <span style=\"display: inline-block; width: 12px; height: 12px; background-color: rgb(10, 44, 83);\"></span>")
    html.append("    <span>High performance</span>")
    html.append("  </div>")
    html.append("  <div style=\"display: flex; align-items: center; gap: 6px;\">")
    html.append("    <span style=\"font-size: 12.5pt; color: #042C53; line-height: 1;\">&#9733;</span>")
    html.append("    <span>Best model per task</span>")
    html.append("  </div>")
    html.append("  <div style=\"display: flex; align-items: center; gap: 6px;\">")
    html.append("    <span style=\"display: inline-block; width: 12px; height: 12px; border: 2px solid #185FA5; box-sizing: border-box; background-color: #f1f5f9;\"></span>")
    html.append("    <span>Best model highlight</span>")
    html.append("  </div>")
    html.append("</div>")

    # Caption
    html.append("<div style=\"width: 970px; text-align: center; font-family: sans-serif; font-size: 11pt; color: #64748b; line-height: 1.4;\">")
    html.append("Model performances are normalized per column independently, where the best performing model is 1.0 (darkest blue) and the worst is 0.0 (lightest blue). Raw metric values are displayed inside each cell.")
    html.append("</div>")

    html.append("\n</body>\n</html>")

    out_file = "plot_modality_table.html"
    with open(out_file, "w") as f:
        f.write("\n".join(html))
    print(f"Saved stacked taxonomy table & performance heatmap figure to {out_file}")

if __name__ == "__main__":
    main()
