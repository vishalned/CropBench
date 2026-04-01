#!/usr/bin/env python3
"""
Collect metrics.json files from Hydra multirun / outputs trees and build CSV + Markdown tables.

Typical layout:
  multirun/YYYY-MM-DD/HH-MM-SS/0/metrics.json
  multirun/.../seed=42/metrics.json

Each metrics.json is expected to include seed (written by train_* scripts), dataset_target,
model_target, trainer, and metrics (flat dict for Lightning, or naive metrics).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Optional, Tuple


def _flatten_metrics(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten nested 'metrics' and prefix test_/val_ keys for wide CSV."""
    row: Dict[str, Any] = {}
    for k, v in obj.items():
        if k == "metrics" and isinstance(v, dict):
            for mk, mv in v.items():
                row[f"metric_{mk}"] = mv
        else:
            row[k] = v
    return row


def find_metrics_files(root: Path) -> List[Path]:
    return sorted(root.rglob("metrics.json"))


def load_rows(paths: List[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in paths:
        try:
            obj = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"Skip {p}: {e}")
            continue
        flat = _flatten_metrics(obj)
        flat["metrics_json_path"] = str(p.resolve())
        rows.append(flat)
    return rows


def infer_group_key(row: Dict[str, Any]) -> str:
    ds = str(row.get("dataset_target", "")).split(".")[-1]
    model = str(row.get("model_target", "")).split(".")[-1]
    tr = str(row.get("trainer", ""))
    return f"{ds}|{model}|{tr}"


def aggregate_by_seed(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mean ± std over seeds for numeric metric_* columns."""
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_group[infer_group_key(r)].append(r)

    summaries: List[Dict[str, Any]] = []
    for key, group in sorted(by_group.items()):
        metric_keys = sorted(
            k
            for k in group[0].keys()
            if k.startswith("metric_") and isinstance(group[0][k], (int, float))
        )
        base = {
            "group": key,
            "n_runs": len(group),
        }
        for mk in metric_keys:
            vals = [
                float(r[mk])
                for r in group
                if mk in r and isinstance(r[mk], (int, float))
            ]
            if not vals:
                continue
            base[f"{mk}_mean"] = mean(vals)
            base[f"{mk}_std"] = stdev(vals) if len(vals) > 1 else 0.0
        summaries.append(base)
    return summaries


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print("No rows to write.")
        return
    keys = sorted({k for r in rows for k in r.keys()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def write_markdown_table(path: Path, rows: List[Dict[str, Any]], max_cols: int = 12) -> None:
    if not rows:
        return
    keys = sorted({k for r in rows for k in r.keys()})
    keys = [k for k in keys if k != "metrics_json_path"][:max_cols]
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for r in rows:
        lines.append(
            "| " + " | ".join(str(r.get(k, ""))[:80] for k in keys) + " |"
        )
    path.write_text("\n".join(lines) + "\n")


def try_plot(summary_rows: List[Dict[str, Any]], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skip plot.")
        return
    # Pick first metric_*_mean column for a simple bar chart
    mean_keys = [k for k in summary_rows[0] if k.endswith("_mean")][:1]
    if not mean_keys:
        return
    mk = mean_keys[0]
    labels = [r["group"][:40] for r in summary_rows]
    vals = [float(r[mk]) for r in summary_rows]
    plt.figure(figsize=(10, max(4, len(labels) * 0.25)))
    plt.barh(labels, vals)
    plt.xlabel(mk)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Wrote plot: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        action="append",
        dest="roots",
        help="Directory to search for metrics.json (repeatable). Default: multirun, outputs",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("analysis/benchmark_results"),
        help="Output directory for CSV/MD",
    )
    ap.add_argument(
        "--plot",
        action="store_true",
        help="If matplotlib is available, write a simple bar chart PNG",
    )
    args = ap.parse_args()

    roots = args.roots
    if not roots:
        roots = [Path("multirun"), Path("outputs")]
    paths: List[Path] = []
    for root in roots:
        if root.is_dir():
            paths.extend(find_metrics_files(root))
        else:
            print(f"Skip missing root: {root}")
    paths = sorted(set(paths))
    print(f"Found {len(paths)} metrics.json under {len(roots)} root(s)")
    if not paths:
        print("No metrics.json files. Run training first or pass --root /path/to/multirun")
        return
    rows = load_rows(paths)
    print(f"Loaded {len(rows)} JSON records")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    write_csv(out_dir / "all_runs.csv", rows)
    write_markdown_table(out_dir / "all_runs.md", rows)

    summary = aggregate_by_seed(rows)
    write_csv(out_dir / "summary_by_dataset_model.csv", summary)
    write_markdown_table(out_dir / "summary_by_dataset_model.md", summary)

    print(f"Wrote: {out_dir / 'all_runs.csv'}")
    print(f"Wrote: {out_dir / 'summary_by_dataset_model.csv'}")

    if args.plot:
        try_plot(summary, out_dir / "summary_bars.png")


if __name__ == "__main__":
    main()
