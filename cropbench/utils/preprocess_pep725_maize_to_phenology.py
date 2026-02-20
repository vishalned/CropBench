"""
Preprocess PEP725 maize (Zea mays) + OpenMeteo data into the generic
`PhenologyTimeSeriesDataset` format.

This script is meant as a one-off utility:

- INPUT:
    - PEP725 phenology data for maize in Germany
      (already downloaded via PhenologyProject) at
      `PhenologyProject/phenology/data/pep725/data/MAI/PEP725_DE_440_000/PEP725_DE_Zea_mays.csv`
    - PEP725 station metadata at
      `PhenologyProject/phenology/data/pep725/data/MAI/PEP725_DE_440_000/PEP725_DE_stations.csv`
    - OpenMeteo daily data stores at
      `PhenologyProject/phenology/data/openmeteo/data/`
      (HDF5 files: `openmeteo_data_store_daily_temperature_2m_mean.h5`,
       `openmeteo_data_store_daily_daylight_duration.h5`)

- OUTPUT:
    - A NumPy `.npz` file with:
        - `X`: object array of length N, where each element is a float32 array
               of shape (T, F) with F=2 (temperature_2m_mean, daylight_duration)
               where T = min(lengths) across all samples (all sequences truncated to common length)
        - `dates`: object array of length N, where each element is an int64 array
               of shape (T,) with dates in YYYYMMDD format (truncated to match T)
        - `field_id`: PEP_ID
        - `year`: YEAR
        - `lat`, `lon`: station coordinates
        - `crop_name`: string array "Zea mays"
    - A CSV file with:
        - columns: field_id, year, lat, lon, crop_name, target_doy, bbch_code
        - `target_doy` = DAY for BBCH=51 (from PEP725)

You can then instantiate:

    from cropbench.datasets import PhenologyTimeSeriesConfig, PhenologyTimeSeriesDataset

    cfg = PhenologyTimeSeriesConfig(
        meteo_npz_path="data/maize_de_meteo.npz",
        phenology_csv_path="data/maize_de_phenology.csv",
        target_column="target_doy",
    )
    ds = PhenologyTimeSeriesDataset(cfg)

Run this script (from the repo root) as:

    python -m cropbench.utils.preprocess_pep725_maize_to_phenology \\
        --pep725_dir PhenologyProject/phenology/data/pep725/data/MAI/PEP725_DE_440_000 \\
        --openmeteo_dir PhenologyProject/phenology/data/openmeteo/data \\
        --out_npz data/maize_de_meteo.npz \\
        --out_csv data/maize_de_phenology.csv
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


def _assign_group_key(src_key: str, loc_id: int, year: int) -> str:
    """
    Re-implement the group key logic from PhenologyProject's OpenMeteoStores.

    Group key is the first 3 hex chars of the SHA1 hash of
    f"{src_key}-{loc_id}-{year}".
    """
    s = f"{src_key}-{loc_id}-{year}"
    h = hashlib.sha1(bytearray(s, encoding="utf-8"), usedforsecurity=False).hexdigest()
    return h[:3]


def _load_pep725_maize(pep725_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load PEP725 maize observations and station metadata.

    Returns
    -------
    df_data : DataFrame
        Columns: PEP_ID, BBCH, YEAR, DAY

    df_stations : DataFrame
        Columns: PEP_ID, LON, LAT, ALT, NAME (and National_ID)
    """
    data_path = pep725_dir / "PEP725_DE_Zea_mays.csv"
    stations_path = pep725_dir / "PEP725_DE_stations.csv"

    if not data_path.is_file():
        raise FileNotFoundError(f"PEP725 data file not found: {data_path}")
    if not stations_path.is_file():
        raise FileNotFoundError(f"PEP725 stations file not found: {stations_path}")

    df_data = pd.read_csv(data_path, sep=";")
    df_stations = pd.read_csv(stations_path, sep=";")

    # Basic sanity checks
    expected_cols_data = {"PEP_ID", "BBCH", "YEAR", "DAY"}
    if not expected_cols_data.issubset(df_data.columns):
        raise ValueError(
            f"Unexpected columns in {data_path}. "
            f"Expected at least {expected_cols_data}, got {set(df_data.columns)}"
        )

    expected_cols_stations = {"PEP_ID", "LON", "LAT"}
    if not expected_cols_stations.issubset(df_stations.columns):
        raise ValueError(
            f"Unexpected columns in {stations_path}. "
            f"Expected at least {expected_cols_stations}, got {set(df_stations.columns)}"
        )

    return df_data, df_stations


def _build_label_table(df_data: pd.DataFrame) -> pd.DataFrame:
    """
    Build a label table with one row per (PEP_ID, YEAR) that has BBCH=51.

    target_doy = DAY for BBCH=51 (if multiple, take the earliest).
    """
    # BBCH code 51 corresponds to the target stage used for maize in PhenologyProject
    df_target = df_data[df_data["BBCH"] == 51].copy()
    if df_target.empty:
        raise ValueError("No BBCH=51 observations found in PEP725 maize data.")

    # If multiple BBCH=51 per (PEP_ID, YEAR), keep the earliest DAY
    df_target = (
        df_target.sort_values(["PEP_ID", "YEAR", "DAY"])
        .groupby(["PEP_ID", "YEAR"], as_index=False)
        .first()
    )

    df_target["target_doy"] = df_target["DAY"].astype(int)
    df_target["bbch_code"] = 51

    return df_target[["PEP_ID", "YEAR", "target_doy", "bbch_code"]]


def _load_openmeteo_series_for_sample(
    openmeteo_dir: Path,
    src_key: str,
    loc_id: int,
    year: int,
    data_keys: List[str],
) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    """
    Load daily OpenMeteo series for a single (src_key, loc_id, year).

    Returns
    -------
    dates : DatetimeIndex
    values : ndarray of shape (T, F) in the order of data_keys
    """
    series_list = []
    dates_ref: pd.DatetimeIndex | None = None

    for data_key in data_keys:
        store_path = openmeteo_dir / f"openmeteo_data_store_daily_{data_key}.h5"
        if not store_path.is_file():
            raise FileNotFoundError(f"OpenMeteo store not found: {store_path}")

        group_key = _assign_group_key(src_key, loc_id, year)
        hdf_key = (
            f"/openmeteo/daily/{data_key}/"
            f"group_{group_key}/src_{src_key}/loc_{loc_id}/year_{year}"
        )

        with pd.HDFStore(store_path, mode="r") as store:
            if hdf_key not in store:
                raise KeyError(
                    f"Key {hdf_key} not found in store {store_path}. "
                    f"This may mean OpenMeteo data was not downloaded for "
                    f"(src={src_key}, loc={loc_id}, year={year})."
                )
            df = store[hdf_key]

        if "date" not in df.columns or data_key not in df.columns:
            raise KeyError(
                f"Expected columns 'date' and '{data_key}' in OpenMeteo frame, "
                f"got {list(df.columns)}"
            )

        df = df.sort_values("date")
        dates = pd.to_datetime(df["date"])
        values = df[data_key].to_numpy()

        if dates_ref is None:
            dates_ref = dates
        else:
            if not dates.equals(dates_ref):
                raise ValueError(
                    "Mismatched date index between OpenMeteo variables for "
                    f"(loc_id={loc_id}, year={year})."
                )

        series_list.append(values)

    assert dates_ref is not None
    # Stack to shape (T, F)
    stacked = np.stack(series_list, axis=-1)
    return dates_ref, stacked


def preprocess_maize(
    pep725_dir: Path,
    openmeteo_dir: Path,
    out_npz: Path,
    out_csv: Path,
) -> None:
    """
    Main preprocessing pipeline.
    """
    src_key = "pep725"  # matches PhenologyProject's KEY_PEP725
    data_keys = ["temperature_2m_mean", "daylight_duration"]

    df_data, df_stations = _load_pep725_maize(pep725_dir)

    # The original PhenologyProject maize dataset (CFM_zea_mays) only uses
    # years in range(1980, 2025) when downloading OpenMeteo data. To avoid
    # requesting weather for years that were never downloaded (e.g. 1950s/1970s),
    # we mirror that logic here, and in addition we will skip any specific
    # (station, year) combinations for which OpenMeteo data is missing.
    year_min_for_meteo = 1980
    df_data = df_data[df_data["YEAR"] >= year_min_for_meteo].copy()

    df_labels = _build_label_table(df_data)

    # Join station metadata (lat, lon) onto labels
    df_st_sel = df_stations[["PEP_ID", "LON", "LAT"]].copy()
    df_labels = df_labels.merge(df_st_sel, on="PEP_ID", how="left")

    if df_labels[["LON", "LAT"]].isna().any().any():
        raise ValueError("Some label rows are missing station coordinates (LON/LAT).")

    samples: List[Tuple[int, int]] = list(
        df_labels[["PEP_ID", "YEAR"]].itertuples(index=False, name=None)
    )

    feature_series: List[np.ndarray] = []
    dates_series: List[pd.DatetimeIndex] = []
    kept_label_indices: List[int] = []
    skipped_count = 0

    print(f"Found {len(samples)} maize site-years with BBCH=51 (years >= {year_min_for_meteo}).")

    for idx, (pep_id, year) in enumerate(
        tqdm(samples, desc="Loading OpenMeteo", unit="sample")
    ):
        try:
            dates, arr = _load_openmeteo_series_for_sample(
                openmeteo_dir=openmeteo_dir,
                src_key=src_key,
                loc_id=int(pep_id),
                year=int(year),
                data_keys=data_keys,
            )
        except KeyError:
            # OpenMeteo data was not downloaded for this (station, year) combo.
            # Skip this sample but keep going for the rest.
            skipped_count += 1
            continue

        feature_series.append(arr)
        dates_series.append(dates)
        kept_label_indices.append(idx)

    if not feature_series:
        raise RuntimeError(
            "No samples have corresponding OpenMeteo data. "
            "Check that the OpenMeteo stores contain data for the "
            "PEP725 stations/years you downloaded."
        )

    print(
        f"Loaded OpenMeteo series for {len(feature_series)} samples; "
        f"skipped {skipped_count} due to missing data."
    )

    # Restrict labels to the samples for which we actually have features
    df_labels = df_labels.iloc[kept_label_indices].reset_index(drop=True)

    # Ensure all series have at least some length and determine common T
    lengths = [a.shape[0] for a in feature_series]
    if any(l == 0 for l in lengths):
        raise ValueError("Some OpenMeteo series are empty.")
    T_common = min(lengths)
    F = feature_series[0].shape[1]

    print(f"Common sequence length T = {T_common}, num_features F = {F}")

    # Convert dates to YYYYMMDD format and truncate all sequences to T_common
    X_list: List[np.ndarray] = []
    dates_list: List[np.ndarray] = []
    
    for dates_dt, arr in zip(dates_series, feature_series):
        # Convert pd.DatetimeIndex to YYYYMMDD integers
        dates_int = np.array([
            int(dt.strftime("%Y%m%d")) for dt in dates_dt
        ], dtype=np.int64)
        
        # Truncate to common length
        X_list.append(arr[:T_common, :].astype(np.float32))  # (T_common, F)
        dates_list.append(dates_int[:T_common])  # (T_common,)
    
    # Convert to object arrays (all sequences are now the same length T_common)
    N_effective = len(X_list)
    X_obj = np.empty(N_effective, dtype=object)
    X_obj[:] = X_list
    dates_obj = np.empty(N_effective, dtype=object)
    dates_obj[:] = dates_list

    # Build metadata arrays (now aligned with filtered df_labels)
    field_id = df_labels["PEP_ID"].to_numpy()
    year = df_labels["YEAR"].to_numpy()
    lon = df_labels["LON"].to_numpy()
    lat = df_labels["LAT"].to_numpy()
    crop_name = np.array(["Zea mays"] * len(df_labels), dtype=object)

    # Save npz
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        X=X_obj,
        dates=dates_obj,
        field_id=field_id,
        year=year,
        lon=lon,
        lat=lat,
        crop_name=crop_name,
    )
    print(f"Saved features to {out_npz}")

    # Save CSV with labels + metadata in the expected format
    df_out = df_labels.copy()
    df_out.rename(columns={"PEP_ID": "field_id", "YEAR": "year"}, inplace=True)
    df_out["crop_name"] = "Zea mays"
    df_out = df_out[
        ["field_id", "year", "LAT", "LON", "crop_name", "target_doy", "bbch_code"]
    ]
    df_out.rename(columns={"LAT": "lat", "LON": "lon"}, inplace=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved labels to {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess PEP725 maize + OpenMeteo into PhenologyTimeSeriesDataset format."
    )
    parser.add_argument(
        "--pep725_dir",
        type=str,
        required=True,
        help="Path to PEP725_DE_440_000 directory "
             "(e.g. PhenologyProject/phenology/data/pep725/data/MAI/PEP725_DE_440_000)",
    )
    parser.add_argument(
        "--openmeteo_dir",
        type=str,
        required=True,
        help="Path to OpenMeteo data directory "
             "(e.g. PhenologyProject/phenology/data/openmeteo/data)",
    )
    parser.add_argument(
        "--out_npz",
        type=str,
        required=True,
        help="Output path for .npz features file (e.g. data/maize_de_meteo.npz)",
    )
    parser.add_argument(
        "--out_csv",
        type=str,
        required=True,
        help="Output path for labels CSV (e.g. data/maize_de_phenology.csv)",
    )

    args = parser.parse_args()
    pep725_dir = Path(args.pep725_dir)
    openmeteo_dir = Path(args.openmeteo_dir)
    out_npz = Path(args.out_npz)
    out_csv = Path(args.out_csv)

    preprocess_maize(
        pep725_dir=pep725_dir,
        openmeteo_dir=openmeteo_dir,
        out_npz=out_npz,
        out_csv=out_csv,
    )


if __name__ == "__main__":
    main()

