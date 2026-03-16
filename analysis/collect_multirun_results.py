#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml  # requires PyYAML


def flatten(d: Dict[str, Any], prefix: str = "", sep: str = ".") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, prefix=key, sep=sep))
        else:
            out[key] = v
    return out


def load_metainfo(path: Path) -> List[Dict[str, Any]]:
    with path.open() as f:
        data = yaml.safe_load(f)
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--metainfo",
        type=Path,
        default=Path("analysis/run_metainfo.yaml"),
        help="Path to run_metainfo.yaml",
    )
    ap.add_argument(
        "--keys",
        nargs="+",
        required=True,
        help="One or more keys from run_metainfo.yaml (e.g. all_nn_baselines)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path (default: analysis/<key>_summary.csv for single key, or analysis/summary_selected.csv)",
    )
    args = ap.parse_args()

    meta_entries = load_metainfo(args.metainfo)
    wanted_keys = set(args.keys)

    # Filter metainfo by requested keys
    selected = [e for e in meta_entries if e.get("key") in wanted_keys]

    # Collect metrics.json files under each run_id
    rows: List[Dict[str, Any]] = []
    for entry in selected:
        run_id = entry["run_id"]  # e.g. "multirun/2026-03-05/20-35-00"
        # key = entry.get("key")
        # tags = entry.get("tags", [])
        # note = entry.get("note", "")

        root = Path(run_id)

        metrics_files = sorted(root.glob("**/metrics.json"))

        for p in metrics_files:
            obj = json.loads(p.read_text())

            rows.append(obj)

    # Union of keys for consistent CSV columns
    all_keys = sorted({k for r in rows for k in r.keys()})

    # Default output path
    if args.out is not None:
        out_csv = args.out
    else:
        out_dir = Path("analysis")
        out_dir.mkdir(parents=True, exist_ok=True)
        if len(wanted_keys) == 1:
            out_csv = out_dir / f"{next(iter(wanted_keys))}_summary.csv"
        else:
            out_csv = out_dir / "summary_selected.csv"

    out_jsonl = out_csv.with_suffix(".jsonl")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    with out_jsonl.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(rows)} rows from {len(selected)} metainfo entries")
    print(f"CSV:  {out_csv}")
    print(f"JSONL:{out_jsonl}")


if __name__ == "__main__":
    main()
