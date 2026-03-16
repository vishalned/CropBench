"""
Preprocess Swiss pixel-level yield mapping data (Perich et al.)
into a simple (N, T, F) time-series format usable by CropBench.

This script is meant as a one-off utility, analogous to
`preprocess_pep725_maize_to_phenology.py`:

- INPUT: CSVs from the external repo. This script can work in two modes:
    1) **Yearly combined, cloud-free data (recommended)** –
       point `--input-dir` to:
           `external_code/Data_Code_Yieldmapping_MS/cloud_free/yearly_train_test_sets/combined`
       which is produced by the upstream preprocessing steps:
           - `01_Preprocess_data/01_Setup_Data.py`
           - `01_Preprocess_data/02_Split_Datasets_TrainTest.py`
           - `01_Preprocess_data/03_Make_Datasets.py`
           - `01_Preprocess_data/14_make_tot_yearly_datasets.py`

    2) **Raw cloudy totals (fallback)** –
       point `--input-dir` to:
           `external_code/Data_Code_Yieldmapping_MS/cloudy_data`
       and the script will internally apply a simple SCL-based
       cloud filter (classes 4, 5, 6) to mimic the upstream
       `cloud_free` step.

- OUTPUT:
    1) A compressed `.npz` file with:
           - `X`: object array of length N, where each element is a float32 array of shape (T_i, F)
             (variable-length sequences, no padding)
           - `dates`: object array of length N, where each element is an int64 array of shape (T_i,)
             with dates in YYYYMMDD format
           - metadata arrays: `coord_id`, `FID`, `harvest_year`, `crop`

    2) A CSV file with N rows containing:
           - `yield` (regression target)
           - metadata columns: `coord_id`, `FID`, `harvest_year`, `crop`

Each sample corresponds to one pixel (`coord_id`) in one harvest year, with
its full temporal sequence of S2-based covariates (optionally filtered to
cloud-free observations).

You can then instantiate:

    from cropbench.datasets import YieldMappingDataset

    ds = YieldMappingDataset(
        npz_path="data/yieldmapping_ww_timeseries.npz",
        targets_csv_path="data/yieldmapping_ww_targets.csv",
        target_column="yield",
    )

Run this script (from the repo root) in the **cloud-free yearly combined** mode as:

    python -m cropbench.utils.preprocess_yieldmapping_switzerland \\
        --input-dir external_code/Data_Code_Yieldmapping_MS/cloud_free/yearly_train_test_sets/combined \\
        --crop ww \\
        --output-npz data/yieldmapping_ww_timeseries.npz \\
        --output-csv data/yieldmapping_ww_targets.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd

# Default S2 band and weather column names used if present in covariate tables
DEFAULT_S2_BANDS: List[str] = [
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B11",
    "B12",
]

DEFAULT_METEO_COLS: List[str] = [
    # Upstream covariates_tot.csv commonly includes these weather/derived columns
    # (names from Perich et al. tables).
    "cum_rain",
    "avg_temp",
    "day_rain",
    "min_temp",
    "max_temp",
    "gdd",
    "rel_sun",
]


DEFAULT_YEARS: List[int] = [2017, 2018, 2019, 2020, 2021]


def _resolve_crop_filenames(crop: str) -> Tuple[str, str]:
    crop = crop.lower()
    if crop in {"cereals", "cereal", "cr"}:
        return "Cereals_covariates_tot.csv", "Cereals_yield_tot.csv"
    if crop in {"ww", "winterwheat", "winter_wheat", "winter-wheat"}:
        return "WW_covariates_tot.csv", "WW_yield_tot.csv"
    raise ValueError(f"Unsupported crop '{crop}'. Expected 'cereals' or 'ww'.")


def _canonical_crop_tag(crop: str) -> str:
    """
    Map CLI crop string to the tag used in upstream filenames.

    Upstream uses 'WW' and 'cereals' in the yearly combined filenames.
    """
    crop = crop.lower()
    if crop in {"cereals", "cereal", "cr"}:
        return "cereals"
    if crop in {"ww", "winterwheat", "winter_wheat", "winter-wheat"}:
        return "WW"
    raise ValueError(f"Unsupported crop '{crop}'. Expected 'cereals' or 'ww'.")


def _pick_feature_columns(df_cov: pd.DataFrame, include_weather: bool) -> List[str]:
    # Start with S2 bands that are actually present
    feat_cols: List[str] = [c for c in DEFAULT_S2_BANDS if c in df_cov.columns]

    if include_weather:
        # Include all meteo-like columns we know about, if present in the covariates table.
        # This keeps the NPZ feature space flexible; downstream can choose any subset.
        weather_cols = [c for c in DEFAULT_METEO_COLS if c in df_cov.columns]
        feat_cols.extend(weather_cols)

    if not feat_cols:
        raise ValueError(
            "No S2 band columns found in covariates table. "
            f"Looked for any of: {DEFAULT_S2_BANDS}"
        )
    return feat_cols


def _infer_yield_column(df_yield: pd.DataFrame) -> str:
    """
    Infer which column holds the yield values.

    The upstream Perich et al. data uses ``dry_yield`` as the yield column,
    but we also support other reasonable names.
    """
    cols = list(df_yield.columns)
    lower_cols = [c.lower() for c in cols]

    # 1) Exact common names
    for name in ["yield", "dry_yield"]:
        if name in lower_cols:
            return cols[lower_cols.index(name)]

    # 2) Any column *containing* "yield"
    cand = [c for c in cols if "yield" in c.lower()]
    if len(cand) == 1:
        return cand[0]

    raise ValueError(
        "Could not unambiguously infer yield column in yield table. "
        f"Available columns: {cols}"
    )


def build_yieldmapping_npz(
    input_dir: Path,
    crop: str,
    output_npz: Path,
    output_csv: Path,
    include_weather: bool = False,
    filter_clouds: bool = True,
) -> None:
    """
    Main preprocessing routine.

    Parameters
    ----------
    input_dir:
        Path to the external repo's ``cloudy_data`` folder.
    crop:
        Either ``'cereals'`` or ``'ww'``.
    output_npz:
        Path to the output ``.npz`` file.
    output_csv:
        Path to the output CSV with yield targets and metadata.
    include_weather:
        If True, also include weather-related covariates when present.
    filter_clouds:
        If True, filter to Sentinel-2 scene classification (SCL) classes 4, 5, 6
        (vegetation, bare soil, water), mirroring the upstream "cloud_free"
        preprocessing.
    """
    input_dir = input_dir.expanduser().resolve()
    output_npz = output_npz.expanduser().resolve()
    output_csv = output_csv.expanduser().resolve()
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # Decide between:
    #   (a) single cloudy totals in cloudy_data (WW_covariates_tot.csv, ...)
    #   (b) yearly combined, cloud-free data in cloud_free/yearly_train_test_sets/combined
    cov_name, yield_name = _resolve_crop_filenames(crop)
    single_cov_path = input_dir / cov_name
    single_yield_path = input_dir / yield_name

    if single_cov_path.is_file() and single_yield_path.is_file():
        # Legacy / fallback mode: use cloudy_data-style totals
        print(f"Detected single total files in {input_dir} (cloudy_data-style).")
        cov_df = pd.read_csv(single_cov_path)
        yield_df = pd.read_csv(single_yield_path)
    else:
        # Preferred mode: yearly combined cloud_free data
        crop_tag = _canonical_crop_tag(crop)
        cov_dfs: List[pd.DataFrame] = []
        yield_dfs: List[pd.DataFrame] = []

        print(
            "Did not find single total files; assuming yearly combined "
            "cloud_free data (e.g. 2017_WW_covariates_tot.csv)."
        )
        for year in DEFAULT_YEARS:
            cov_path = input_dir / f"{year}_{crop_tag}_covariates_tot.csv"
            y_path = input_dir / f"{year}_{crop_tag}_yield_tot.csv"
            if not cov_path.is_file() or not y_path.is_file():
                print(f"  [!] Skipping year {year}: missing {cov_path} or {y_path}")
                continue
            print(f"  Loading covariates for {year} from: {cov_path}")
            cov_year = pd.read_csv(cov_path)
            print(f"  Loading yield for {year} from: {y_path}")
            y_year = pd.read_csv(y_path)
            cov_dfs.append(cov_year)
            yield_dfs.append(y_year)

        if not cov_dfs or not yield_dfs:
            raise FileNotFoundError(
                f"No yearly combined covariates/yield files found in {input_dir} "
                f"for crop='{crop}'."
            )

        cov_df = pd.concat(cov_dfs, ignore_index=True)
        yield_df = pd.concat(yield_dfs, ignore_index=True)
        print(
            f"Concatenated yearly combined data: covariates rows={len(cov_df)}, "
            f"yield rows={len(yield_df)}"
        )

    # Optionally filter to "cloud-free" SCL classes (4, 5, 6).
    # This is essential when working directly from cloudy_data, but when
    # using cloud_free/yearly_train_test_sets/combined the data has already
    # been filtered upstream, so this will usually be a no-op.
    if filter_clouds and "scl_class" in cov_df.columns:
        before = len(cov_df)
        cov_df = cov_df[cov_df["scl_class"].isin([4, 5, 6])]
        after = len(cov_df)
        print(f"Filtered covariates on scl_class [4,5,6]: {before} -> {after} rows")

    if "coord_id" not in cov_df.columns:
        raise KeyError("Expected column 'coord_id' in covariates table.")
    if "coord_id" not in yield_df.columns:
        raise KeyError("Expected column 'coord_id' in yield table.")

    # Upstream treats one sample as (harvest_year, coord_id). Ensure we can build that key.
    if "harvest_year" not in cov_df.columns:
        raise KeyError(
            "Expected column 'harvest_year' in covariates table for pixel-year grouping."
        )
    if "harvest_year" not in yield_df.columns:
        raise KeyError(
            "Expected column 'harvest_year' in yield table for pixel-year grouping."
        )

    # Create a stable UID matching upstream cross-year scripts: "{harvest_year}_{coord_id}"
    # Note: coord_id may repeat across years; grouping by coord_id alone would mix years.
    cov_df = cov_df.copy()
    yield_df = yield_df.copy()
    cov_df["uid"] = (
        cov_df["harvest_year"].astype(str) + "_" + cov_df["coord_id"].astype(str)
    )
    yield_df["uid"] = (
        yield_df["harvest_year"].astype(str) + "_" + yield_df["coord_id"].astype(str)
    )

    # Ensure we only keep pixels (coord_id) that appear in both tables
    common_uids = np.intersect1d(cov_df["uid"].unique(), yield_df["uid"].unique())
    cov_df = cov_df[cov_df["uid"].isin(common_uids)]
    yield_df = yield_df[yield_df["uid"].isin(common_uids)]

    if cov_df.empty or yield_df.empty:
        raise ValueError(
            "No overlapping (harvest_year, coord_id) between covariates and yield tables."
        )

    # Choose feature columns
    feature_cols = _pick_feature_columns(cov_df, include_weather=include_weather)
    print(f"Using {len(feature_cols)} feature columns: {feature_cols}")

    # Infer yield column name and build mapping coord_id -> yield
    yield_col = _infer_yield_column(yield_df)
    yield_map: Dict[str, float] = yield_df.set_index("uid")[yield_col].to_dict()

    # Basic metadata columns if present
    has_fid = "FID" in cov_df.columns
    has_year = "harvest_year" in cov_df.columns

    # Group by pixel-year. This matches the intended sample definition and prevents
    # accidental mixing of multiple years into one sequence.
    groups = cov_df.groupby("uid")
    num_samples = len(groups)
    print(f"Found {num_samples} unique pixel-year (uid) sequences.")

    F = len(feature_cols)
    print(f"Number of features: {F}")

    # Store variable-length sequences (no padding)
    X_list: List[np.ndarray] = []
    dates_list: List[np.ndarray] = []
    uids: List[str] = []
    ids: List[int] = []
    fids: List[str] = []
    years: List[int] = []
    crops: List[str] = []
    yields: List[float] = []

    has_date_col = "date" in cov_df.columns

    for idx, (uid, g) in enumerate(groups):
        # Sort by date if available
        if has_date_col:
            g_sorted = g.sort_values("date")
        else:
            g_sorted = g

        # Filter NaNs in feature columns (this drops rows with any NaN in features)
        inner = g_sorted[feature_cols].dropna(axis=0, how="any")
        cur_len = len(inner)
        if cur_len == 0:
            # Skip completely empty sequences
            continue

        # Extract features
        X_sample = inner.to_numpy(dtype=np.float32)  # (T_i, F)
        X_list.append(X_sample)

        # Extract and convert dates to YYYYMMDD format
        # IMPORTANT: dates must match features exactly (one date per feature row)
        if has_date_col:
            # Get dates for the rows that survived NaN filtering (using the index from inner)
            dates_raw = g_sorted.loc[inner.index, "date"].values

            # Convert dates to YYYYMMDD integers - MUST match cur_len exactly
            dates_int = []
            for d in dates_raw:
                # Handle NaN dates: use placeholder (0) to maintain length
                if pd.isna(d):
                    dates_int.append(0)
                    continue

                # Handle different date formats
                try:
                    if isinstance(d, str):
                        # Try parsing string dates
                        if len(d) == 8 and d.isdigit():
                            # Already in YYYYMMDD format
                            dates_int.append(int(d))
                        else:
                            dt = pd.to_datetime(d)
                            dates_int.append(int(dt.strftime("%Y%m%d")))
                    elif isinstance(d, (pd.Timestamp, np.datetime64)):
                        dt = pd.to_datetime(d)
                        dates_int.append(int(dt.strftime("%Y%m%d")))
                    else:
                        # Try converting to datetime
                        dt = pd.to_datetime(d)
                        dates_int.append(int(dt.strftime("%Y%m%d")))
                except Exception:
                    # If date can't be parsed, use placeholder (0) to maintain length
                    # This ensures dates_array always matches feature length
                    dates_int.append(0)

            dates_array = np.array(dates_int, dtype=np.int64)
            # Sanity check: dates must match feature length exactly
            if len(dates_array) != cur_len:
                raise ValueError(
                    f"Date conversion error: got {len(dates_array)} dates but {cur_len} feature rows "
                    f"for uid={uid}"
                )
        else:
            # No dates available - create array of zeros with same length as features
            dates_array = np.zeros(cur_len, dtype=np.int64)

        dates_list.append(dates_array)
        uids.append(str(uid))

        # coord_id is still useful metadata even though uid is the sample key
        coord_id_val = g["coord_id"].iloc[0]
        ids.append(coord_id_val)

        if has_fid:
            fid_val = g["FID"].iloc[0]
        else:
            fid_val = ""
        fids.append(fid_val)

        # harvest_year is required above, so this is always present
        year_val = int(g["harvest_year"].iloc[0])
        years.append(year_val)

        crops.append(crop.lower())

        y_val = float(yield_map[str(uid)])
        yields.append(y_val)

    # Convert lists to arrays, ensuring N matches
    N_effective = len(uids)
    uid_arr = np.asarray(uids, dtype=object)
    coord_id_arr = np.asarray(ids)
    fid_arr = np.asarray(fids)
    year_arr = np.asarray(years)
    crop_arr = np.asarray(crops)
    y_arr = np.asarray(yields, dtype=np.float32)

    # Convert X_list and dates_list to object arrays for variable-length storage
    X_obj = np.empty(N_effective, dtype=object)
    X_obj[:] = X_list
    dates_obj = np.empty(N_effective, dtype=object)
    dates_obj[:] = dates_list

    # Compute statistics
    seq_lengths = [len(x) for x in X_list]
    T_min, T_max, T_mean = min(seq_lengths), max(seq_lengths), np.mean(seq_lengths)
    print(
        f"Final dataset: N={N_effective}, T_min={T_min}, T_max={T_max}, T_mean={T_mean:.1f}, F={F}"
    )

    # Save npz
    np.savez_compressed(
        output_npz,
        X=X_obj,
        dates=dates_obj,
        uid=uid_arr,
        coord_id=coord_id_arr,
        FID=fid_arr,
        harvest_year=year_arr,
        crop=crop_arr,
        feature_names=np.array(feature_cols, dtype=object),
    )
    print(f"Wrote npz to: {output_npz}")

    # Save targets CSV
    out_df = pd.DataFrame(
        {
            "uid": uid_arr,
            "coord_id": coord_id_arr,
            "FID": fid_arr,
            "harvest_year": year_arr,
            "crop": crop_arr,
            "yield": y_arr,
        }
    )
    out_df.to_csv(output_csv, index=False)
    print(f"Wrote targets CSV to: {output_csv}")


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Preprocess Swiss yield mapping data into (N, T, F) time series for CropBench."
    )
    p.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help=(
            "Path to external data directory. Recommended: "
            "'cloud_free/yearly_train_test_sets/combined' from the upstream "
            "Perich et al. repo "
            "(e.g. external_code/Data_Code_Yieldmapping_MS/cloud_free/"
            "yearly_train_test_sets/combined). As a fallback, you can also "
            "point to 'cloudy_data' and the script will apply an SCL-based "
            "cloud filter."
        ),
    )
    p.add_argument(
        "--crop",
        type=str,
        default="ww",
        choices=["ww", "cereals"],
        help="Which crop to process ('ww' or 'cereals').",
    )
    p.add_argument(
        "--output-npz",
        type=str,
        required=True,
        help="Output path for npz file (e.g. data/yieldmapping_ww_timeseries.npz).",
    )
    p.add_argument(
        "--output-csv",
        type=str,
        required=True,
        help="Output path for targets CSV (e.g. data/yieldmapping_ww_targets.csv).",
    )
    p.add_argument(
        "--include-weather",
        action="store_true",
        help="Include weather covariates if present in covariate table.",
    )
    p.add_argument(
        "--no-cloud-filter",
        action="store_true",
        help="Disable SCL cloud filtering (use all S2 observations).",
    )
    return p


def main() -> None:
    parser = _build_argparser()
    args = parser.parse_args()

    build_yieldmapping_npz(
        input_dir=Path(args.input_dir),
        crop=args.crop,
        output_npz=Path(args.output_npz),
        output_csv=Path(args.output_csv),
        include_weather=args.include_weather,
        filter_clouds=not args.no_cloud_filter,
    )


if __name__ == "__main__":
    main()
