import os
import json
import glob
import numpy as np
import pandas as pd

OUTPUTS_DIR = "/home/vnedungadi/CropBench/outputs"
CSV_PATH = "/home/vnedungadi/CropBench/analysis/results.csv"

TASKS = [
    {"name": "CyBench (US)",    "folder": "exp-cybench_US",  "dtype": "cybench",     "metric": "R²"},
    {"name": "CyBench (SN)",    "folder": "exp-cybench_SN",  "dtype": "cybench",     "metric": "R²"},
    {"name": "CyBench (DE)",    "folder": "exp-cybench_DE",  "dtype": "cybench",     "metric": "R²"},
    {"name": "YieldSat",        "folder": "exp-yieldsat",    "dtype": "yieldsat",    "metric": "R²"},
    {"name": "BreizhCrop",      "folder": "exp-breizhcrop",   "dtype": "breizhcrop",   "metric": "F1-Score"},
    {"name": "CropHarvest",     "folder": "exp-cropharvest",  "dtype": "cropharvest",  "metric": "F1-Score"},
    {"name": "Phenology (DE)",  "folder": "exp-phenology",   "dtype": "phenology",   "metric": "MAE"},
]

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

def get_seed_values(paths, dtype):
    vals = []
    for p in sorted(paths):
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
    return vals

def main():
    rows = []
    
    models = [
        ("RF", "all_features", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "rf", "all_features", "*", "metrics.json"))),
        ("RF", "cropfm_comparison", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "rf", "cropfm_comparison" if has_c else "all_features", "*", "metrics.json"))),
        
        ("LSTM", "all_features", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "lstm", "all_features", "*", "metrics.json"))),
        ("LSTM", "cropfm_comparison", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "lstm", "cropfm_comparison" if has_c else "all_features", "*", "metrics.json"))),
        
        ("Transformer", "all_features", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "transformer", "all_features", "*", "metrics.json"))),
        ("Transformer", "cropfm_comparison", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "transformer", "cropfm_comparison" if has_c else "all_features", "*", "metrics.json"))),
        
        ("TabPFN", "all_features", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "tabpfn", "all_features", "*", "metrics.json"))),
        
        ("Galileo + RF", "FM_comparison", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "galileo", "FM_comparison", "rf", "*", "metrics.json"))),
        ("Galileo FT", "FM_comparison", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "galileo", "FM_comparison", "full", "*", "metrics.json"))),
        
        ("CropFM + RF", "constrained", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "cropfm", "cropfm_comparison" if has_c else "all_features", "rf", "*", "metrics.json"))),
        ("CropFM FT", "constrained", lambda f, has_c: glob.glob(os.path.join(OUTPUTS_DIR, f, "cropfm", "cropfm_comparison" if has_c else "all_features", "full", "*", "metrics.json"))),
    ]

    for model_name, setting, path_fn in models:
        row = {"Model": model_name, "Setting": setting}
        for task in TASKS:
            folder = task["folder"]
            dtype = task["dtype"]
            has_c = folder in HAS_CROPFM_COMPARISON

            paths = path_fn(folder, has_c)
            vals = get_seed_values(paths, dtype)

            if vals:
                m = float(np.mean(vals))
                s = float(np.std(vals))
                row[task["name"]] = f"{m:.4f} ± {s:.4f}"
            else:
                row[task["name"]] = "N/A"
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    print(f"Results successfully saved to CSV: {CSV_PATH}")

if __name__ == "__main__":
    main()
