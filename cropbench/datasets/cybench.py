"""
CY-Bench Dataset Wrapper

Simplified wrapper for CY-Bench crop yield forecasting dataset.
Reimplemented to minimize dependencies on cybench packages.
"""

from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional

import numpy as np
import pandas as pd
import torch

from .base import BaseCropDataset

# CY-Bench constants (redefined to avoid dependency)
KEY_LOC = "adm_id"
KEY_YEAR = "year"
KEY_TARGET = "yield"
KEY_DATES = "dates"

# Crop calendar / season configuration (mirrors CY-Bench defaults)
MIN_INPUT_YEAR = 2000
MAX_INPUT_YEAR = 2023
FORECAST_LEAD_TIME = "middle-of-season"
SPINUP_DAYS = 90

# Crop calendar column names (same semantics as upstream)
CROP_CALENDAR_DOYS = ["sos", "eos"]
CROP_CALENDAR_DATES = ["sos_date", "eos_date", "cutoff_date"]
KEY_CROP_SEASON = "crop_season"

# Feature columns (simplified - can be extended)
SOIL_PROPERTIES = ["awc", "bulk_density"]
LOCATION_PROPERTIES = ["latitude", "longitude"]
TIME_SERIES_INPUTS = {
    "meteo": ["tmin", "tmax", "tavg", "prec", "cwb", "rad"], # cwb -> climate water balance (prec - evapotranspiration), rad -> solar radiation
    "fpar": ["fpar"],
    "ndvi": ["ndvi"],
    "soil_moisture": ["ssm"],
}

FEATURE_GROUPINGS = {
    "meteo": ["tmin", "tmax", "tavg", "prec", "cwb", "rad"],
    "fpar": ["fpar"],
    "ndvi": ["ndvi"],
    "soil_moisture": ["ssm"],
    "soil": ["awc", "bulk_density"],
}

# Time series predictors (flattened list of all temporal variables)
TIME_SERIES_PREDICTORS = sum(TIME_SERIES_INPUTS.values(), [])

# Aggregation functions (mirrors CY-Bench defaults)
TIME_SERIES_AGGREGATIONS = {
    "tmin": "min",
    "tmax": "max",
    "tavg": "mean",
    "prec": "sum",
    "cwb": "sum",
    "rad": "mean",
    "fpar": "mean",
    "ndvi": "mean",
    "ssm": "mean",
}

# Internal key used when combining all time series into a single DataFrame
KEY_COMBINED_TS = "combined_ts"


def align_inputs_and_labels(
    df_y: pd.DataFrame, dfs_x: Dict[str, pd.DataFrame]
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Align inputs and labels to have common indices (KEY_LOC, KEY_YEAR).

    This ensures that every sample in df_y will have corresponding data in all input dataframes.
    Filters df_y to only include (location, year) pairs that exist in ALL input dataframes.

    Args:
        df_y: Target/label DataFrame with index (KEY_LOC, KEY_YEAR)
        dfs_x: Dictionary of input DataFrames (can have 1, 2, or 3 level indices)
            1 level is : adm_id
            2 level is : adm_id, year
            3 level is : adm_id, year, date

    Returns:
        Tuple of (filtered df_y, filtered dfs_x)
    """
    # Start with all (location, year) pairs from labels
    index_y_selection = set(df_y.index.values)  # adm_id, harvest_year pairs

    # Filter to only keep (location, year) pairs that exist in ALL input dataframes
    for df_x in dfs_x.values():
        index_names = df_x.index.names

        if len(index_names) == 1:
            # Static data: check if location exists
            index_y_selection = {
                (loc_id, year)
                for loc_id, year in index_y_selection
                if loc_id in df_x.index
            }
        elif len(index_names) == 2:
            # Yearly data: check if (location, year) exists
            index_y_selection = index_y_selection.intersection(set(df_x.index.values))
        elif len(index_names) == 3:
            # Temporal data: check if (location, year) exists (ignore date level)
            temporal_indices = set(
                [(loc_id, year) for loc_id, year, _ in df_x.index.values]
            )
            index_y_selection = index_y_selection.intersection(temporal_indices)

    df_y = df_y.loc[list(index_y_selection)]

    # Filter input data to only include relevant locations and years
    index_y_locations = set([loc_id for loc_id, _ in index_y_selection])
    index_y_years = set([year for _, year in index_y_selection])

    for x in dfs_x:
        df_x = dfs_x[x]

        index_names = df_x.index.names

        if len(index_names) == 1:
            # Static data: filter by locations
            df_x = df_x.loc[list(index_y_locations)]
        elif len(index_names) == 2:
            # Yearly data: filter by (location, year) pairs
            df_x = df_x.loc[list(index_y_selection)]
        elif len(index_names) == 3:
            # Temporal data: filter by year range and then by location/year
            df_x = df_x.reset_index()
            df_x = df_x[
                (df_x[KEY_YEAR] >= min(index_y_years))
                & (df_x[KEY_YEAR] <= max(index_y_years))
                & (df_x[KEY_LOC].isin(index_y_locations))
            ]
            df_x = df_x.set_index(index_names)

        dfs_x[x] = df_x

    return df_y, dfs_x


def _add_cutoff_days(df: pd.DataFrame, lead_time: str) -> pd.DataFrame:
    """
    Add a column with cutoff days relative to end of season.

    This mirrors cybench.datasets.alignment.add_cutoff_days.
    """
    if "day" in lead_time:
        df["cutoff_days"] = int(lead_time.split("-")[0])
    else:
        # season-based lead times
        if lead_time == "middle-of-season":
            df["cutoff_days"] = (df["season_length"] // 2).astype(int)
        elif lead_time == "quarter-of-season":
            df["cutoff_days"] = (df["season_length"] // 4).astype(int)
        else:
            raise Exception(f'Unrecognized lead time "{lead_time}"')
    return df


def compute_crop_season_window(
    df: pd.DataFrame,
    min_year: int,
    max_year: int,
    lead_time: str = FORECAST_LEAD_TIME,
) -> pd.DataFrame:
    """
    Compute crop season window used for forecasting.

    This is a light reimplementation of cybench.datasets.alignment.compute_crop_season_window
    and is fully generic across crops and countries.
    """
    # Keep only location and DOY columns
    df = df[[KEY_LOC] + CROP_CALENDAR_DOYS]

    # Ensure DOYs are integers and within [1, 366]
    df = df.astype({k: int for k in CROP_CALENDAR_DOYS})

    invalid_sos = df[(df["sos"] < 0) | (df["sos"] > 366)]
    assert invalid_sos.empty, "Error: Some 'sos' values are out of range [0, 366]!"
    df["sos"] = df["sos"].clip(1, 366)

    invalid_eos = df[(df["eos"] < 0) | (df["eos"] > 366)]
    assert invalid_eos.empty, "Error: Some 'eos' values are out of range [0, 366]!"
    df["eos"] = df["eos"].clip(1, 366)

    # Expand crop calendar across all years in [min_year, max_year]
    df = pd.concat(
        [df.assign(**{KEY_YEAR: yr}) for yr in range(min_year, max_year + 1)],
        ignore_index=True,
    )

    # Convert DOYs to dates (year + day-of-year)
    df["sos_date"] = pd.to_datetime(df[KEY_YEAR] * 1000 + df["sos"], format="%Y%j")
    df["eos_date"] = pd.to_datetime(df[KEY_YEAR] * 1000 + df["eos"], format="%Y%j")

    # Handle seasons that start in previous year (sos > eos)
    df["sos_date"] = np.where(
        (df["sos"] > df["eos"]),
        df["sos_date"] + pd.offsets.DateOffset(years=-1),
        df["sos_date"],
    )

    # Season length in days
    df["season_length"] = (df["eos_date"] - df["sos_date"]).dt.days
    assert df[df["season_length"] > 366].empty

    # Add cutoff days and resulting season-window length
    df = _add_cutoff_days(df, lead_time)
    df["cutoff_date"] = df["eos_date"] - pd.to_timedelta(df["cutoff_days"], unit="d")
    df["season_window_length"] = df["season_length"] + SPINUP_DAYS - df["cutoff_days"]

    # Drop intermediate columns no longer needed
    df.drop(columns=CROP_CALENDAR_DOYS + ["season_length", "cutoff_days"], inplace=True)

    return df


def interpolate_time_series_data(
    dfs: List[pd.DataFrame], df_crop_season: pd.DataFrame, max_season_window_length: int
) -> pd.DataFrame:
    """
    Interpolate daily time series onto a fixed crop-season window.

    This is a light re-implementation of
    `cybench.datasets.alignment.interpolate_time_series_data`.
    """
    # Combine time series data (all share the same MultiIndex)
    df_ts = pd.concat(dfs, join="outer", axis=1)

    # Create a dataframe with all dates for every location and year
    df_all_dates = df_crop_season[["cutoff_date"]].copy()
    df_all_dates["date"] = df_all_dates.apply(
        lambda r: pd.date_range(
            end=r["cutoff_date"], periods=max_season_window_length, freq="D"
        ),
        axis=1,
    )
    df_all_dates = df_all_dates.explode("date").drop(columns=["cutoff_date"])
    df_all_dates.reset_index(inplace=True)
    df_all_dates.set_index([KEY_LOC, KEY_YEAR, "date"], inplace=True)

    # Merge to get all dates in time series data
    df_ts = df_ts.merge(df_all_dates, how="outer", on=[KEY_LOC, KEY_YEAR, "date"])
    del df_all_dates

    # Interpolate missing values forward in time, then fill remaining NAs with 0
    df_ts = df_ts.sort_index().interpolate(method="linear")
    df_ts.fillna(0.0, inplace=True)

    return df_ts


def aggregate_time_series_data(
    df_ts: pd.DataFrame, aggregate_time_series_to: str
) -> pd.DataFrame:
    """
    Aggregate time series data to the specified resolution.

    Args:
        df_ts: Time series data at daily resolution.
        aggregate_time_series_to: "week" or "dekad".
    """
    if aggregate_time_series_to not in ["week", "dekad", "month"]:
        raise Exception(
            f"Unsupported time series aggregation resolution {aggregate_time_series_to}"
        )

    # Ensure "date" is a column (not just an index level)
    if "date" not in df_ts.columns:
        assert "date" in df_ts.index.names
        df_ts = df_ts.reset_index()

    if aggregate_time_series_to == "month":
        df_ts["month"] = df_ts["date"].dt.month
        group_key = "month"
    elif aggregate_time_series_to == "week":
        df_ts["week"] = df_ts["date"].dt.isocalendar().week
        group_key = "week"
    else:
        # Dekadal index within a year
        def _dekad_from_date(d: pd.Timestamp) -> int:
            # 3 dekads per month, numbered 1..36
            return (d.month - 1) * 3 + (1 if d.day <= 10 else 2 if d.day <= 20 else 3)

        df_ts["dekad"] = df_ts["date"].apply(_dekad_from_date)
        group_key = "dekad"

    ts_aggrs = {k: TIME_SERIES_AGGREGATIONS[k] for k in TIME_SERIES_PREDICTORS}
    # Keep one representative date per group
    ts_aggrs["date"] = "min"

    df_ts = (
        df_ts.groupby([KEY_LOC, KEY_YEAR, group_key], observed=True)
        .agg(ts_aggrs)
        .reset_index()
    )
    df_ts.drop(columns=[group_key], inplace=True)

    return df_ts


def trim_time_series_data(
    sample: Dict[str, np.ndarray], num_time_steps: int, time_series_keys: List[str]
) -> Dict[str, np.ndarray]:
    """
    Trim or left-pad time series to the provided number of time steps.

    Mirrors `cybench.util.data.trim_time_series_data`.
    """
    for k in time_series_keys:
        if sample[k].shape[0] > num_time_steps:
            sample[k] = sample[k][-num_time_steps:]
        elif sample[k].shape[0] < num_time_steps:
            sample[k] = np.pad(
                sample[k],
                (num_time_steps - sample[k].shape[0], 0),
                mode="constant",
                constant_values=0.0,
            )
    return sample


# Supported crops and countries (from CY-Bench)
DATASETS = {
    "maize": [
        "AO",
        "AR",
        "AT",
        "BE",
        "BF",
        "BG",
        "BR",
        "CN",
        "CZ",
        "DE",
        "DK",
        "EE",
        "EL",
        "ES",
        "ET",
        "FI",
        "FR",
        "HR",
        "HU",
        "IE",
        "IN",
        "IT",
        "LS",
        "LT",
        "LV",
        "MG",
        "ML",
        "MW",
        "MX",
        "MZ",
        "NE",
        "NL",
        "PL",
        "PT",
        "RO",
        "SE",
        "SK",
        "SN",
        "TD",
        "US",
        "ZA",
        "ZM",
    ],
    "wheat": [
        "AR",
        "AT",
        "AU",
        "BE",
        "BG",
        "BR",
        "CN",
        "CZ",
        "DE",
        "DK",
        "EE",
        "EL",
        "ES",
        "FI",
        "FR",
        "HR",
        "HU",
        "IE",
        "IN",
        "IT",
        "LT",
        "LV",
        "NL",
        "PL",
        "PT",
        "RO",
        "SE",
        "SK",
        "US",
    ],
}


class CYBenchYieldDataset(BaseCropDataset):
    """
    CY-Bench Crop Yield Forecasting Dataset.

    Simplified implementation that reads CY-Bench data directly from CSV files
    without heavy dependencies on the original cybench package.

    Dataset naming convention: "maize_DE" or "wheat_FR" for single country.

    Returns:
        __getitem__ returns (x_dict, y_scalar, extras_dict) where:
        - x_dict: Dictionary with feature tensors:
            * Static features (scalar tensors): 'awc', 'bulk_density', 'latitude', 'longitude'
            * Temporal features (1D array tensors): 'tmin', 'tmax', 'tavg', 'prec', 'cwb', 'rad', 'fpar', 'ndvi', 'ssm'
        - y_scalar: Yield target as scalar tensor (float32)
        - extras_dict: Dictionary with 'location_id', 'year', 'crop', 'countries'

    Args:
        dataset_name: Dataset name in format "crop_COUNTRY" (e.g., "maize_DE", "wheat_FR")
        root_dir: Root directory containing CY-Bench data (required)
        split: Dataset split ('train', 'val', 'test') - temporal split by years
        train_years: List of years for training (if None, uses default split)
        val_years: List of years for validation (if None, uses default split)
        test_years: List of years for testing (if None, uses default split)
        preprocess: Optional dictionary with preprocessing configuration
            enabled: bool, default True
            aggregate_time_series_to: str, default "dekad"
            max_season_window_length: int, default None
            trim_to_365: bool, default True
    """

    CROPS = ["maize", "wheat"]

    def __init__(
        self,
        dataset_name: str,
        root_dir: str,
        split: str = "train",
        train_years: Optional[List[int]] = None,
        val_years: Optional[List[int]] = None,
        test_years: Optional[List[int]] = None,
        preprocess: Optional[Dict[str, Any]] = None,
    ):
        self.root_dir = Path(root_dir)

        if not self.root_dir.exists():
            raise ValueError(f"Data directory not found: {root_dir}")

        # Parse dataset name (e.g., "maize_DE")
        self.crop = dataset_name.split("_")[0]
        self.country = dataset_name.split("_")[1]  # single country only

        if self.crop not in DATASETS:
            raise ValueError(
                f"Unsupported crop: {self.crop}. Must be one of {list(DATASETS.keys())}"
            )

        # Load data
        # y is a dataframe with columns: adm_id, harvest_year, yield
        # dfs_x is a dictionary of dataframes with keys: meteo, fpar, ndvi, soil_moisture, soil, location, cropseason
        # for example meteo is a dataframe with columns: adm_id, year, date, tmin, tmax, tavg, prec, cwb, rad
        # fpar is a dataframe with columns: adm_id, year, date, fpar
        # ndvi is a dataframe with columns: adm_id, year, date, ndvi
        # soil_moisture is a dataframe with columns: adm_id, year, date, ssm
        # soil is a dataframe with columns: adm_id, awc, bulk_density
        # location is a dataframe with columns: adm_id, latitude, longitude
        # cropseason is a dataframe with columns: adm_id, year, sos_date, eos_date, cutoff_date, season_window_length
        self._df_y, self._dfs_x = self._load_data()

        # Align inputs and labels FIRST (like CY-Bench does)
        # This ensures all samples have data in all dataframes
        self._df_y, self._dfs_x = align_inputs_and_labels(self._df_y, self._dfs_x)

        # Cache a global season-window length across all years BEFORE splitting.
        # This mirrors CY-Bench's Dataset.max_season_window_length and ensures that
        # interpolation/aggregation and any downstream normalization can assume a
        # consistent maximum window length across train/val/test splits.
        self._global_max_season_window_length: Optional[int] = None
        if KEY_CROP_SEASON in self._dfs_x:
            season_lengths_all = self._dfs_x[KEY_CROP_SEASON][
                "season_window_length"
            ].astype(int)
            self._global_max_season_window_length = int(season_lengths_all.max())

        # Handle splits AFTER alignment (like CY-Bench's split_on_years)
        self.split = split

        # Get available years from aligned data
        self.all_years = sorted(list(set(self._df_y.index.get_level_values(KEY_YEAR))))

        # Set default splits if not provided (roughly 60/20/remaining_pyears)
        # train is from 2003 - 2013 (both included, 11 years)
        # val is from 2014-2016 (both included, 3 years)
        # test is from 2017-2021 (both included, 5 years)
        if train_years is None or val_years is None or test_years is None:
            n_years = len(self.all_years)
            n_train = int(n_years * 0.6)
            n_val = int(n_years * 0.2)

            train_years = self.all_years[:n_train]
            val_years = self.all_years[n_train : n_train + n_val]
            test_years = self.all_years[n_train + n_val :]

        self.train_years = train_years
        self.val_years = val_years
        self.test_years = test_years

        # Filter by split years (like CY-Bench's split_on_years)
        if split == "train":
            split_years = train_years
        elif split == "val":
            split_years = val_years
        elif split == "test":
            split_years = test_years
        else:
            raise ValueError(
                f"Unknown split: {split}. Must be 'train', 'val', or 'test'"
            )

        # Filter dataframe by years (similar to _split_df_on_index)
        self._df_y = self._df_y[
            self._df_y.index.get_level_values(KEY_YEAR).isin(split_years)
        ]

        # Also filter input dataframes by years (for dataframes with year in index)
        for x in self._dfs_x:
            df_x = self._dfs_x[x]
            index_names = df_x.index.names
            if index_names is None:
                continue

            n_levels = len(index_names)
            if n_levels >= 2:  # Has year level
                # Filter by years
                if n_levels == 2:
                    # (location, year) - filter directly
                    df_x = df_x[df_x.index.get_level_values(KEY_YEAR).isin(split_years)]
                elif n_levels == 3:
                    # (location, year, date) - filter by year level
                    df_x = df_x[df_x.index.get_level_values(KEY_YEAR).isin(split_years)]
                self._dfs_x[x] = df_x
            # For n_levels == 1 (static data), keep as is (no year filtering needed)

        # Cache / preprocessing properties
        self._sequence_length = None
        self._num_features = None
        self._feature_names = None
        self._max_season_window_length: Optional[int] = None
        self._aggregate_time_series_to: Optional[str] = None

        self.preprocess = preprocess
        self.feature_groupings = FEATURE_GROUPINGS.copy()
        self.time_series_predictors = TIME_SERIES_PREDICTORS.copy()
        use_expert_features = False
        if preprocess:
            use_expert_features = preprocess.get("use_expert_features", False)

        if use_expert_features:
            self.feature_groupings = {
                "meteo": [
                    "tmin", "tmax", "tavg", "prec_sum", "prec_max", "rad", "cwb",
                    "gdd", "cum_gdd", "cum_prec", "cum_cwb", "tmin_lt_0", "tmax_gt_35", "prec_lt_1"
                ],
                "fpar": ["fpar", "cum_fpar"],
                "ndvi": ["ndvi", "cum_ndvi"],
                "soil_moisture": ["ssm"],
                "soil": ["awc", "bulk_density"],
            }
            self.time_series_predictors = [
                "tmin", "tmax", "tavg", "prec_sum", "prec_max", "rad", "cwb",
                "gdd", "cum_gdd", "cum_prec", "cum_cwb", "tmin_lt_0", "tmax_gt_35", "prec_lt_1",
                "fpar", "cum_fpar", "ndvi", "cum_ndvi", "ssm"
            ]

        # CY-Bench style preprocessing based on config
        if preprocess and preprocess.get("enabled", False):
            self.preprocess_raw_data(
                aggregate_time_series_to=preprocess.get(
                    "aggregate_time_series_to", "dekad"
                ),
                max_season_window_length=preprocess.get("max_season_window_length"),
                trim_to_365=preprocess.get("trim_to_365", True),
                use_expert_features=use_expert_features,
            )

    def _load_data(self) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """Load data from CSV files."""
        df_y = pd.DataFrame()
        dfs_x = {}
        df_crop_cal = None

        # Check if cybench-data subdirectory exists
        cybench_data_dir = self.root_dir / "cybench-data"
        if cybench_data_dir.exists():
            base_data_dir = cybench_data_dir
        else:
            # Fallback to root_dir directly
            base_data_dir = self.root_dir

        path_data_cn = base_data_dir / self.crop / self.country

        if not path_data_cn.exists():
            raise ValueError(f"Data directory not found for {self.crop}/{self.country}")

        # Load yield targets
        yield_file = path_data_cn / f"yield_{self.crop}_{self.country}.csv"
        if yield_file.exists():
            df_y_cn = pd.read_csv(yield_file)
            df_y_cn = df_y_cn.rename(columns={"harvest_year": KEY_YEAR})
            df_y_cn = df_y_cn[[KEY_LOC, KEY_YEAR, KEY_TARGET]]
            df_y_cn = df_y_cn.dropna(axis=0)
            df_y_cn = df_y_cn[df_y_cn[KEY_TARGET] > 0.0]
            df_y_cn.set_index([KEY_LOC, KEY_YEAR], inplace=True)
            df_y = pd.concat([df_y, df_y_cn], axis=0)

        # Load crop calendar and compute crop season window (if available)
        crop_cal_file = path_data_cn / f"crop_calendar_{self.crop}_{self.country}.csv"
        if crop_cal_file.exists():
            df_crop_cal_cn = pd.read_csv(crop_cal_file)
            df_crop_cal_cn = compute_crop_season_window(
                df_crop_cal_cn,
                MIN_INPUT_YEAR,
                MAX_INPUT_YEAR,
            )
            # For now only single-country datasets are supported, so we can
            # simply assign; if multi-country is added later, these should be concatenated.
            df_crop_cal = df_crop_cal_cn

        # Load time series data
        for ts_name, ts_cols in TIME_SERIES_INPUTS.items():
            ts_file = path_data_cn / f"{ts_name}_{self.crop}_{self.country}.csv"
            if not ts_file.exists():
                # File doesn't exist - skip silently (some features may be optional)
                continue

            try:
                df_ts = pd.read_csv(ts_file)

                # Check if required columns exist
                if KEY_LOC not in df_ts.columns:
                    print(
                        f"Warning: Column '{KEY_LOC}' not found in {ts_file.name}, skipping..."
                    )
                    continue
                if "date" not in df_ts.columns:
                    print(
                        f"Warning: Column 'date' not found in {ts_file.name}, skipping..."
                    )
                    continue

                df_ts["date"] = pd.to_datetime(df_ts["date"], format="%Y%m%d")
                df_ts[KEY_YEAR] = df_ts["date"].dt.year

                # Set index - only include columns that exist
                index_cols = [KEY_LOC, KEY_YEAR, "date"]
                available_cols = [
                    col for col in index_cols + ts_cols if col in df_ts.columns
                ]
                df_ts = df_ts[available_cols]
                df_ts.set_index(index_cols, inplace=True)

                if ts_name not in dfs_x:
                    dfs_x[ts_name] = df_ts
                else:
                    dfs_x[ts_name] = pd.concat([dfs_x[ts_name], df_ts], axis=0)
            except Exception as e:
                print(f"Warning: Error loading {ts_file.name}: {e}, skipping...")
                continue

        # Load static features (soil, location)
        soil_file = path_data_cn / f"soil_{self.crop}_{self.country}.csv"
        if soil_file.exists():
            df_soil = pd.read_csv(soil_file)
            df_soil = df_soil[[KEY_LOC] + SOIL_PROPERTIES]
            df_soil.set_index([KEY_LOC], inplace=True)
            if "soil" not in dfs_x:
                dfs_x["soil"] = df_soil
            else:
                dfs_x["soil"] = pd.concat([dfs_x["soil"], df_soil], axis=0)

        location_file = path_data_cn / f"location_{self.crop}_{self.country}.csv"
        if location_file.exists():
            df_location = pd.read_csv(location_file)
            df_location = df_location[[KEY_LOC] + LOCATION_PROPERTIES]
            df_location.set_index([KEY_LOC], inplace=True)
            if "location" not in dfs_x:
                dfs_x["location"] = df_location
            else:
                dfs_x["location"] = pd.concat([dfs_x["location"], df_location], axis=0)

        # If crop calendar is available, add crop season info to dfs_x so that
        # align_inputs_and_labels will also require a valid crop-season entry.
        if df_crop_cal is not None:
            dfs_x[KEY_CROP_SEASON] = df_crop_cal.set_index([KEY_LOC, KEY_YEAR])

        return df_y, dfs_x

    def preprocess_raw_data(
        self,
        aggregate_time_series_to: Optional[str] = "dekad",
        max_season_window_length: Optional[int] = None,
        trim_to_365: bool = True,
        use_expert_features: bool = False,
    ) -> "CYBenchYieldDataset":
        """
        Apply CY-Bench style preprocessing to raw time series.

        This performs:
        - interpolation of daily time series onto a fixed crop-season window
          (ending at the forecast cutoff date)
        - optional aggregation to weekly or dekadal resolution
        - optional trimming of the season window length to at most 365 days
        - replacement of multiple time-series inputs with a single combined stream

        After calling this method, temporal features returned by ``__getitem__``
        will correspond to the truncated/aggregated crop-season window and
        all sequences for a given resolution will have the same length.
        """
        if KEY_CROP_SEASON not in self._dfs_x:
            raise ValueError(
                "Cannot preprocess raw data because crop calendar / crop season "
                "information is missing."
            )

        df_crop_season = self._dfs_x[KEY_CROP_SEASON].copy()
        if (
            "season_window_length" not in df_crop_season.columns
            or "cutoff_date" not in df_crop_season.columns
        ):
            raise ValueError(
                "Crop season dataframe must contain 'season_window_length' and 'cutoff_date' columns."
            )

        # Determine maximum season-window length across all locations/years.
        # Prefer the global value computed before splitting (so all splits
        # share the same base window length), falling back to the per-split
        # max if for some reason it was not set.
        if getattr(self, "_global_max_season_window_length", None) is not None:
            max_len = int(self._global_max_season_window_length)
        else:
            season_lengths = df_crop_season["season_window_length"].astype(int)
            if season_lengths.empty:
                raise ValueError("Crop season dataframe is empty after alignment.")
            max_len = int(season_lengths.max())
        if max_season_window_length is not None:
            max_len = min(max_len, int(max_season_window_length))
        if trim_to_365:
            max_len = min(max_len, 365)

        self._max_season_window_length = max_len

        # Collect time-series inputs and keep non-time-series inputs unchanged
        ts_inputs: List[pd.DataFrame] = []
        non_ts_dfs: Dict[str, pd.DataFrame] = {}

        for name, df in self._dfs_x.items():
            if df.empty:
                continue

            index_names = df.index.names
            if index_names is None:
                non_ts_dfs[name] = df
                continue

            # Temporal data indexed by (location, year, date)
            if len(index_names) == 3 and "date" in index_names:
                # Cast known time-series predictors to float
                cols_to_cast = [c for c in df.columns if c in TIME_SERIES_PREDICTORS]
                if cols_to_cast:
                    df = df.astype({c: "float" for c in cols_to_cast})
                ts_inputs.append(df)
            else:
                non_ts_dfs[name] = df

        if not ts_inputs:
            # Nothing to do
            return self

        # Interpolate daily time series to fixed-length crop-season window
        df_ts = interpolate_time_series_data(
            ts_inputs, df_crop_season, self._max_season_window_length
        )

        if use_expert_features:
            # 1. Daily Derived Features
            tbase = 10.0 if self.crop == "maize" else 0.0
            tupper = 30.0
            df_ts["gdd"] = (df_ts["tavg"] - tbase).clip(lower=0.0, upper=tupper)

            group_keys = [KEY_LOC, KEY_YEAR]
            df_ts["cum_gdd"] = df_ts.groupby(group_keys, observed=True)["gdd"].cumsum()
            df_ts["cum_prec"] = df_ts.groupby(group_keys, observed=True)["prec"].cumsum()
            df_ts["cum_cwb"] = df_ts.groupby(group_keys, observed=True)["cwb"].cumsum()

            if "ndvi" in df_ts.columns:
                df_ts["cum_ndvi"] = df_ts.groupby(group_keys, observed=True)["ndvi"].cumsum()
            else:
                df_ts["cum_ndvi"] = 0.0

            if "fpar" in df_ts.columns:
                df_ts["cum_fpar"] = df_ts.groupby(group_keys, observed=True)["fpar"].cumsum()
            else:
                df_ts["cum_fpar"] = 0.0

            df_ts["tmin_lt_0"] = (df_ts["tmin"] < 0.0).astype(float)
            df_ts["tmax_gt_35"] = (df_ts["tmax"] > 35.0).astype(float)
            df_ts["prec_lt_1"] = (df_ts["prec"] < 1.0).astype(float)

            # For prec, we need both sum and max, so create copy columns to aggregate them differently
            df_ts["prec_sum"] = df_ts["prec"]
            df_ts["prec_max"] = df_ts["prec"]

            # 2. 30-day (monthly) aggregation anchored to cutoff_date
            # Join with df_crop_season to get cutoff_date
            df_ts = df_ts.join(df_crop_season[["cutoff_date"]], on=[KEY_LOC, KEY_YEAR])
            dates = df_ts.index.get_level_values("date")
            day_offset = (df_ts["cutoff_date"] - dates).dt.days
            window_idx = day_offset // 30

            # Group keys for aggregation
            df_ts["window_idx"] = window_idx

            agg_funcs = {
                "tmin": "min",
                "tmax": "max",
                "tavg": "mean",
                "prec_sum": "sum",
                "prec_max": "max",
                "rad": "mean",
                "cwb": "mean",
                "gdd": "sum",
                "cum_gdd": "max",
                "cum_prec": "max",
                "cum_cwb": "mean",
                "ndvi": "mean",
                "cum_ndvi": "max",
                "fpar": "mean",
                "cum_fpar": "max",
                "ssm": "mean",
                "tmin_lt_0": "sum",
                "tmax_gt_35": "sum",
                "prec_lt_1": "sum",
            }

            # Only keep aggregation keys that actually exist in the dataframe
            agg_funcs = {col: fn for col, fn in agg_funcs.items() if col in df_ts.columns}

            # We want to perform the aggregation grouping by KEY_LOC, KEY_YEAR, window_idx
            df_ts = df_ts.reset_index()

            # Perform aggregation
            df_ts_agg = df_ts.groupby([KEY_LOC, KEY_YEAR, "window_idx"], observed=True).agg(agg_funcs)

            # Now reconstruct the date level of the index.
            # To keep the index format compatible with standard [KEY_LOC, KEY_YEAR, "date"],
            # we compute dates as: cutoff_date - window_idx * 30 days.
            # Let's get cutoff_date for the grouped indices
            df_cutoff = df_crop_season[["cutoff_date"]].copy()

            df_ts_agg = df_ts_agg.join(df_cutoff, on=[KEY_LOC, KEY_YEAR])

            # Set the "date" column:
            df_ts_agg["date"] = df_ts_agg["cutoff_date"] - pd.to_timedelta(df_ts_agg.index.get_level_values("window_idx") * 30, unit="D")

            # Drop window_idx and cutoff_date columns, reset index, and set back to [KEY_LOC, KEY_YEAR, "date"]
            df_ts_agg = df_ts_agg.reset_index().drop(columns=["window_idx", "cutoff_date"])
            df_ts = df_ts_agg.set_index([KEY_LOC, KEY_YEAR, "date"]).sort_index()

            # Set the preprocessed aggregation label
            self._aggregate_time_series_to = "expert_30d"
        else:
            # Optional aggregation to weekly / dekadal / monthly resolution
            if aggregate_time_series_to is not None:
                if aggregate_time_series_to not in ["week", "dekad", "month"]:
                    raise ValueError(
                        f"Unsupported aggregation resolution: {aggregate_time_series_to}. "
                        "Only 'week', 'dekad', and 'month' are supported."
                    )
                # Ensure "date" is a column for aggregation
                df_ts = df_ts.reset_index()
                df_ts = aggregate_time_series_data(df_ts, aggregate_time_series_to)
                # Restore MultiIndex (location, year, date)
                df_ts = df_ts.set_index([KEY_LOC, KEY_YEAR, "date"]).sort_index()
                self._aggregate_time_series_to = aggregate_time_series_to
            else:
                df_ts = df_ts.sort_index()
                self._aggregate_time_series_to = None

        # Replace raw time series inputs with combined time series
        non_ts_dfs[KEY_COMBINED_TS] = df_ts
        self._dfs_x = non_ts_dfs

        # Reset cached properties so they reflect the preprocessed view
        self._sequence_length = None
        self._num_features = None
        self._feature_names = None

        return self

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self._df_y)

    def _convert_dates_to_int(self, dates: Any) -> torch.Tensor:
        """
        Convert a 1D array-like of dates to int64 YYYYMMDD values.

        Accepts:
        - numpy datetime64 arrays (e.g. df_loc.index.values)
        - lists/arrays that can be cast to datetime64[D]
        Returns:
        - torch.LongTensor of shape (T,) with YYYYMMDD integers
        """
        dates_np = np.asarray(dates).astype("datetime64[D]")
        date_strs = dates_np.astype(str)
        yyyymmdd = np.array(
            [int(s.replace("-", "")) for s in date_strs], dtype=np.int64
        )
        return torch.from_numpy(yyyymmdd)

    def __getitem__(
        self, idx: int
    ) -> Tuple[Dict[str, Any], torch.Tensor, Dict[str, Any]]:
        """
        Get a single sample from the dataset.

        Returns:
            X: Dictionary with feature tensors:
                * meteo: torch.Tensor of shape (F, T) - fixed-length time series (tmin, tmax, tavg, prec, cwb, rad)
                * fpar: torch.Tensor of shape (F, T) - fixed-length time series (fpar)
                * ndvi: torch.Tensor of shape (F, T) - fixed-length time series (ndvi)
                * soil_moisture: torch.Tensor of shape (F, T) - fixed-length time series (ssm)
                * soil: torch.Tensor of shape (2) - static features (awc, bulk_density)
            - y: target value (float)
            - extras: dictionary with additional metadata
                - 'coord_id': location ID (str)
                - 'year': harvest year (int)
                - 'crop': crop name (str)
                - 'dates': dictionary with dates for temporal features
                - 'feature_names': list of feature names
                - 'feature_groupings': dictionary with feature groupings
                - 'latitude': latitude (float)
                - 'longitude': longitude (float)
        """
        # Get sample index
        loc_id, year = self._df_y.index[idx]

        # Ensure year is an integer (pandas might return numpy int64)
        if hasattr(year, "item"):
            year = year.item()
        year = int(year)

        # Start with metadata
        sample = {
            KEY_LOC: loc_id,
            KEY_YEAR: year,
            KEY_TARGET: float(self._df_y.loc[(loc_id, year), KEY_TARGET]),
            "crop": self.crop,
            "country": self.country,
            KEY_DATES: {},
        }

        # Extract features (following CY-Bench's _get_feature_data approach)
        for x in self._dfs_x:
            df = self._dfs_x[x]

            # Skip if empty
            if df.empty:
                continue

            index_names = df.index.names
            if index_names is None:
                continue

            n_levels = len(index_names)

            # (1) Static data -- indexed only by location
            if n_levels == 1:
                if loc_id not in df.index:
                    continue
                # Convert to dict and merge
                static_data = df.loc[loc_id]
                if isinstance(static_data, pd.Series):
                    sample = {**static_data.to_dict(), **sample}
                else:
                    sample = {**static_data.iloc[0].to_dict(), **sample}

            # (2) Yearly data -- indexed by (location, year)
            elif n_levels == 2:
                if (loc_id, year) not in df.index:
                    continue
                yearly_data = df.loc[(loc_id, year)]
                if isinstance(yearly_data, pd.Series):
                    sample = {**yearly_data.to_dict(), **sample}
                else:
                    sample = {**yearly_data.iloc[0].to_dict(), **sample}

            # (3) Temporal data -- indexed by (location, year, date)
            elif n_levels == 3:
                try:
                    df_loc = df.xs((loc_id, year), drop_level=True)
                except KeyError:
                    continue

                if len(df_loc) == 0:
                    continue

                # Preprocessed / combined time series: apply optional trimming to fixed length
                if x == KEY_COMBINED_TS and self._max_season_window_length is not None:
                    ts_data = {
                        col: df_loc[col].values
                        for col in df_loc.columns
                        if col in self.time_series_predictors
                    }
                    if not ts_data:
                        continue

                    # Determine number of time steps after aggregation
                    if self._aggregate_time_series_to is None:
                        num_time_steps = self._max_season_window_length
                    elif self._aggregate_time_series_to == "week":
                        num_time_steps = int(
                            np.ceil(self._max_season_window_length / 7.0)
                        )
                    elif self._aggregate_time_series_to == "dekad":
                        num_time_steps = int(
                            np.ceil(self._max_season_window_length / 10.0)
                        )
                    elif self._aggregate_time_series_to == "month":
                        num_time_steps = int(
                            np.ceil(self._max_season_window_length / 30.0)
                        )
                    elif self._aggregate_time_series_to == "expert_30d":
                        num_time_steps = int(
                            np.ceil(self._max_season_window_length / 30.0)
                        )
                    else:
                        raise ValueError(f"Unknown aggregation: {self._aggregate_time_series_to}")

                    ts_data = trim_time_series_data(
                        ts_data, num_time_steps, list(ts_data.keys())
                    )

                    # Dates: mirror the same trimming / padding behaviour
                    dates = df_loc.index.values
                    if dates.shape[0] > num_time_steps:
                        dates = dates[-num_time_steps:]
                    elif dates.shape[0] < num_time_steps:
                        if dates.shape[0] == 0:
                            # If somehow no dates remain, create a dummy range
                            dates = np.arange(num_time_steps)
                        else:
                            pad = np.full(
                                shape=(num_time_steps - dates.shape[0],),
                                fill_value=dates[0],
                            )
                            dates = np.concatenate([pad, dates])

                    for col, values in ts_data.items():
                        sample[col] = values
                        sample[KEY_DATES][col] = self._convert_dates_to_int(dates)
                else:
                    # Raw (un-preprocessed) temporal data: just expose as-is
                    for col in df_loc.columns:
                        sample[col] = df_loc[col].values
                        # Store dates for this feature
                        sample[KEY_DATES][col] = self._convert_dates_to_int(
                            df_loc.index.values
                        )

        # Convert to tuple format for BaseCropDataset compatibility
        # Extract target and core metadata
        y = torch.tensor(sample[KEY_TARGET], dtype=torch.float32)
        extras = {
            "location_id": sample[KEY_LOC],
            "year": sample[KEY_YEAR],
            "crop": sample["crop"],
            "country": sample["country"],
            "date": sample[KEY_DATES],
            "feature_names": list(self.feature_groupings.keys()),
            "latitude": sample["latitude"],
            "longitude": sample["longitude"],
            "feature_groupings": self.feature_groupings,
        }

        # Remove metadata from features dict.
        # Explicitly keep only numeric/static and temporal feature columns as x_dict;
        # known date-like metadata (from crop calendar) stay out of features.
        feature_keys_to_exclude = [
            KEY_LOC,
            KEY_YEAR,
            KEY_TARGET,
            KEY_DATES,
            "crop",
            "country",
            # Crop-season date columns should be treated as metadata, not features
            "sos_date",
            "eos_date",
            "cutoff_date",
            "season_window_length",
            # "latitude",
            # "longitude",
        ]
        x_dict: Dict[str, Any] = {
            k: v for k, v in sample.items() if k not in feature_keys_to_exclude
        }

        x_grouped = {
            key: torch.stack(
                [
                    torch.as_tensor(x_dict[feature_name], dtype=torch.float32)
                    for feature_name in features
                ]
            )
            for key, features in self.feature_groupings.items()
        }

        return x_grouped, y, extras

    @property
    def num_classes(self) -> int:
        """Return the number of classes (1 for regression)."""
        return 1

    @property
    def sequence_length(self) -> int:
        """Return the maximum sequence length of temporal features."""
        if self._sequence_length is None:
            # Get a sample to determine sequence length
            x_dict, y, extras = self[0]
            # Find maximum length among temporal features (tensors)
            max_len = 0
            for key, value in x_dict.items():
                if isinstance(value, torch.Tensor):
                    if value.dim() == 2 and value.shape[-1] > max_len:
                        max_len = value.shape[-1]
                    elif value.dim() == 1 and key != "soil" and len(value) > max_len:
                        max_len = len(value)
            self._sequence_length = (
                max_len if max_len > 0 else 365
            )  # Default to 365 if no temporal features
        return self._sequence_length

    @property
    def num_features(self) -> int:
        """Return the total number of features (static + temporal)."""
        if self._num_features is None:
            # Count all features
            x_dict, y, extras = self[0]
            self._num_features = len(x_dict)
        return self._num_features

    def get_split(self, split: str) -> "CYBenchYieldDataset":
        """
        Get a specific dataset split.

        Args:
            split: One of 'train', 'val', 'test'

        Returns:
            New CYBenchYieldDataset instance for the requested split
        """
        return CYBenchYieldDataset(
            dataset_name=f"{self.crop}_{self.country}",
            root_dir=str(self.root_dir),
            split=split,
            train_years=self.train_years,
            val_years=self.val_years,
            test_years=self.test_years,
            preprocess=self.preprocess,
        )
