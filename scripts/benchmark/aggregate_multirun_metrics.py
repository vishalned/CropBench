#!/usr/bin/env python3
"""
Collect metrics.json files from Hydra multirun / outputs trees and build CSV + Markdown tables.

Typical layout:
  multirun/YYYY-MM-DD/HH-MM-SS/0/metrics.json
  multirun/.../seed=42/metrics.json

Hydra job dirs are detected via a sibling .hydra folder; jobs without metrics.json are listed
in failed_runs.csv (missing_metrics), and unreadable JSON as invalid_json.

Each metrics.json is expected to include seed (written by train_* scripts), dataset_target,
model_target, trainer, and metrics (flat dict for Lightning, or naive metrics).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Tuple

# Hydra multirun: .../HH-MM-SS/<job>/.hydra — job is a numeric index or seed=...
_TIME_DIR = re.compile(r"^\d{2}-\d{2}-\d{2}$")
_JOB_NAME = re.compile(r"^\d+$|^seed=.+$")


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


def is_hydra_job_dir(path: Path) -> bool:
    """True if path looks like a Hydra job output dir (time sweep / job index)."""
    if not path.is_dir():
        return False
    if not (path / ".hydra").is_dir():
        return False
    if not _TIME_DIR.match(path.parent.name):
        return False
    return bool(_JOB_NAME.match(path.name))


def find_hydra_job_dirs(root: Path) -> List[Path]:
    """Discover job dirs by finding .hydra folders (avoids scanning unrelated trees)."""
    job_dirs: set[Path] = set()
    for hydra in root.rglob(".hydra"):
        if not hydra.is_dir():
            continue
        job = hydra.parent
        if is_hydra_job_dir(job):
            job_dirs.add(job.resolve())
    return sorted(job_dirs)


def load_rows(paths: List[Path]) -> Tuple[List[Dict[str, Any]], List[Tuple[Path, str]]]:
    rows: List[Dict[str, Any]] = []
    invalid: List[Tuple[Path, str]] = []
    for p in paths:
        try:
            obj = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"Skip {p}: {e}")
            invalid.append((p.resolve(), str(e)))
            continue
        flat = _flatten_metrics(obj)
        flat["metrics_json_path"] = str(p.resolve())
        rows.append(flat)
    return rows, invalid


def collect_failed_runs(
    job_dirs: List[Path], invalid_json: List[Tuple[Path, str]]
) -> List[Dict[str, str]]:
    """Runs with no metrics.json (under discovered Hydra jobs) or unreadable JSON."""
    failed: List[Dict[str, str]] = []
    seen_run: set[str] = set()
    for d in job_dirs:
        m = d / "metrics.json"
        if not m.is_file():
            key = str(d.resolve())
            seen_run.add(key)
            failed.append(
                {
                    "run_path": key,
                    "reason": "missing_metrics",
                    "detail": "",
                }
            )
    for p, err in invalid_json:
        run = str(p.parent.resolve())
        if run in seen_run:
            continue
        seen_run.add(run)
        failed.append(
            {
                "run_path": run,
                "reason": "invalid_json",
                "detail": err,
            }
        )
    failed.sort(key=lambda r: (r["run_path"], r["reason"]))
    return failed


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
    args = ap.parse_args()

    roots = args.roots
    if not roots:
        roots = [Path("multirun"), Path("outputs")]
    paths: List[Path] = []
    job_dirs: List[Path] = []
    for root in roots:
        if root.is_dir():
            paths.extend(find_metrics_files(root))
            job_dirs.extend(find_hydra_job_dirs(root))
        else:
            print(f"Skip missing root: {root}")
    paths = sorted(set(paths))
    job_dirs = sorted(set(job_dirs))
    print(f"Found {len(paths)} metrics.json under {len(roots)} root(s)")
    print(f"Found {len(job_dirs)} Hydra job director(ies) (via .hydra)")

    rows, invalid_json = load_rows(paths)
    failed = collect_failed_runs(job_dirs, invalid_json)
    n_missing = sum(1 for f in failed if f["reason"] == "missing_metrics")
    n_bad = sum(1 for f in failed if f["reason"] == "invalid_json")
    print(f"Loaded {len(rows)} JSON records; failed runs: {len(failed)} ({n_missing} missing metrics.json, {n_bad} invalid JSON)")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if failed:
        write_csv(out_dir / "failed_runs.csv", failed)
        print(f"Wrote: {out_dir / 'failed_runs.csv'}")
        _max_print = 50
        for i, f in enumerate(failed):
            if i >= _max_print:
                print(f"  ... and {len(failed) - _max_print} more (see failed_runs.csv)")
                break
            detail = f.get("detail") or ""
            if detail:
                print(f"  FAILED [{f['reason']}] {f['run_path']}: {detail[:200]}")
            else:
                print(f"  FAILED [{f['reason']}] {f['run_path']}")

    if not paths and not failed:
        print("No metrics.json files and no Hydra job dirs. Run training first or pass --root /path/to/multirun")
        return

    if not rows:
        print("No valid metrics rows; only failed_runs.csv was written (if any).")
        return

    write_csv(out_dir / "all_runs.csv", rows)
    write_markdown_table(out_dir / "all_runs.md", rows)

    summary = aggregate_by_seed(rows)
    write_csv(out_dir / "summary_by_dataset_model.csv", summary)
    write_markdown_table(out_dir / "summary_by_dataset_model.md", summary)

    print(f"Wrote: {out_dir / 'all_runs.csv'}")
    print(f"Wrote: {out_dir / 'summary_by_dataset_model.csv'}")


if __name__ == "__main__":
    main()
