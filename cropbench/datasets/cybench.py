"""
CY-Bench Dataset Wrapper

Simplified wrapper for CY-Bench crop yield forecasting dataset.
Reimplemented to minimize dependencies on cybench packages.
"""

import os
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import pandas as pd
import numpy as np
import torch

from .base import BaseCropDataset

# CY-Bench constants (redefined to avoid dependency)
KEY_LOC = "adm_id"
KEY_YEAR = "year"
KEY_TARGET = "yield"
KEY_DATES = "dates"


def align_inputs_and_labels(df_y: pd.DataFrame, dfs_x: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Align inputs and labels to have common indices (KEY_LOC, KEY_YEAR).
    
    This ensures that every sample in df_y will have corresponding data in all input dataframes.
    Filters df_y to only include (location, year) pairs that exist in ALL input dataframes.
    
    Args:
        df_y: Target/label DataFrame with index (KEY_LOC, KEY_YEAR)
        dfs_x: Dictionary of input DataFrames (can have 1, 2, or 3 level indices)
    
    Returns:
        Tuple of (filtered df_y, filtered dfs_x)
    """
    # Start with all (location, year) pairs from labels
    index_y_selection = set(df_y.index.values)
    
    # Filter to only keep (location, year) pairs that exist in ALL input dataframes
    for df_x in dfs_x.values():
        if df_x.empty:
            continue
            
        index_names = df_x.index.names
        
        if index_names is None:
            continue
        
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
            temporal_indices = set([(loc_id, year) for loc_id, year, _ in df_x.index.values])
            index_y_selection = index_y_selection.intersection(temporal_indices)
    
    # Filter the labels to only include common (location, year) pairs
    if len(index_y_selection) == 0:
        return pd.DataFrame(), {}
    
    df_y = df_y.loc[list(index_y_selection)]
    
    if df_y.empty:
        return df_y, {}
    
    # Filter input data to only include relevant locations and years
    index_y_locations = set([loc_id for loc_id, _ in index_y_selection])
    index_y_years = set([year for _, year in index_y_selection])
    
    for x in dfs_x:
        df_x = dfs_x[x]
        if df_x.empty:
            continue
            
        index_names = df_x.index.names
        
        if index_names is None:
            continue
        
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

# Supported crops and countries (from CY-Bench)
DATASETS = {
    "maize": [
        "AO", "AR", "AT", "BE", "BF", "BG", "BR", "CN", "CZ", "DE", "DK", "EE", "EL", "ES",
        "ET", "FI", "FR", "HR", "HU", "IE", "IN", "IT", "LS", "LT", "LV", "MG", "ML", "MW",
        "MX", "MZ", "NE", "NL", "PL", "PT", "RO", "SE", "SK", "SN", "TD", "US", "ZA", "ZM",
    ],
    "wheat": [
        "AR", "AT", "AU", "BE", "BG", "BR", "CN", "CZ", "DE", "DK", "EE", "EL", "ES", "FI",
        "FR", "HR", "HU", "IE", "IN", "IT", "LT", "LV", "NL", "PL", "PT", "RO", "SE", "SK", "US",
    ],
}

# Feature columns (simplified - can be extended)
SOIL_PROPERTIES = ["awc", "bulk_density"]
LOCATION_PROPERTIES = ["latitude", "longitude"]
TIME_SERIES_INPUTS = {
    "meteo": ["tmin", "tmax", "tavg", "prec", "cwb", "rad"],
    "fpar": ["fpar"],
    "ndvi": ["ndvi"],
    "soil_moisture": ["ssm"],
}


class CYBenchYieldDataset(BaseCropDataset):
    """
    CY-Bench Crop Yield Forecasting Dataset.
    
    Simplified implementation that reads CY-Bench data directly from CSV files
    without heavy dependencies on cybench packages.
    
    Dataset naming convention: "maize_DE" or "wheat_FR" or "maize_DE_FR" for multiple countries.
    
    Returns:
        __getitem__ returns (x_dict, y_scalar, extras_dict) where:
        - x_dict: Dictionary with feature tensors:
            * Static features (scalar tensors): 'awc', 'bulk_density', 'latitude', 'longitude'
            * Temporal features (1D array tensors): 'tmin', 'tmax', 'tavg', 'prec', 'cwb', 'rad', 'fpar', 'ndvi', 'ssm'
        - y_scalar: Yield target as scalar tensor (float32)
        - extras_dict: Dictionary with 'location_id', 'year', 'crop', 'countries'
    
    Args:
        dataset_name: Dataset name in format "crop_COUNTRY" (e.g., "maize_DE", "wheat_FR")
                     or "crop_COUNTRY1_COUNTRY2" for multiple countries
        root_dir: Root directory containing CY-Bench data (required)
        split: Dataset split ('train', 'val', 'test') - temporal split by years
        train_years: List of years for training (if None, uses default split)
        val_years: List of years for validation (if None, uses default split)
        test_years: List of years for testing (if None, uses default split)
    """
    
    CROPS = ['maize', 'wheat']
    
    def __init__(
        self,
        dataset_name: str,
        root_dir: str,
        split: str = 'train',
        train_years: Optional[List[int]] = None,
        val_years: Optional[List[int]] = None,
        test_years: Optional[List[int]] = None,
    ):
        self.root_dir = Path(root_dir)
        
        if not self.root_dir.exists():
            raise ValueError(f"Data directory not found: {root_dir}")
        
        # Parse dataset name (e.g., "maize_DE" or "maize_DE_FR")
        parts = dataset_name.split('_')
        if len(parts) < 2:
            raise ValueError(f"Invalid dataset name: {dataset_name}. Expected format: 'crop_COUNTRY'")
        
        self.crop = parts[0]
        self.countries = parts[1:]
        
        if self.crop not in DATASETS:
            raise ValueError(f"Unsupported crop: {self.crop}. Must be one of {list(DATASETS.keys())}")
        
        # Validate countries
        for country in self.countries:
            if country not in DATASETS[self.crop]:
                raise ValueError(
                    f"Country {country} not available for {self.crop}. "
                    f"Available countries: {DATASETS[self.crop]}"
                )
        
        # Load data
        self._df_y, self._dfs_x = self._load_data()
        
        if self._df_y.empty:
            raise ValueError(f"No data found for {dataset_name}")
        
        # Align inputs and labels FIRST (like CY-Bench does)
        # This ensures all samples have data in all dataframes
        self._df_y, self._dfs_x = align_inputs_and_labels(self._df_y, self._dfs_x)
        
        if self._df_y.empty:
            raise ValueError(
                f"No aligned data found for {dataset_name}. "
                "This may indicate missing temporal data for all samples."
            )
        
        # Handle splits AFTER alignment (like CY-Bench's split_on_years)
        self.split = split
        
        # Get available years from aligned data
        all_years = sorted(list(set(self._df_y.index.get_level_values(KEY_YEAR))))
        
        # Set default splits if not provided (roughly 60/20/20)
        if train_years is None or val_years is None or test_years is None:
            n_years = len(all_years)
            n_train = int(n_years * 0.6)
            n_val = int(n_years * 0.2)
            
            train_years = all_years[:n_train]
            val_years = all_years[n_train:n_train + n_val]
            test_years = all_years[n_train + n_val:]
        
        self.train_years = train_years
        self.val_years = val_years
        self.test_years = test_years
        
        # Filter by split years (like CY-Bench's split_on_years)
        if split == 'train':
            split_years = train_years
        elif split == 'val':
            split_years = val_years
        elif split == 'test':
            split_years = test_years
        else:
            raise ValueError(f"Unknown split: {split}. Must be 'train', 'val', or 'test'")
        
        # Filter dataframe by years (similar to _split_df_on_index)
        self._df_y = self._df_y[self._df_y.index.get_level_values(KEY_YEAR).isin(split_years)]
        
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
        
        # Cache properties
        self._sequence_length = None
        self._num_features = None
        self._feature_names = None
    
    def _load_data(self) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """Load data from CSV files."""
        df_y = pd.DataFrame()
        dfs_x = {}
        
        # Check if cybench-data subdirectory exists
        cybench_data_dir = self.root_dir / "cybench-data"
        if cybench_data_dir.exists():
            base_data_dir = cybench_data_dir
        else:
            # Fallback to root_dir directly
            base_data_dir = self.root_dir
        
        for country in self.countries:
            path_data_cn = base_data_dir / self.crop / country
            
            if not path_data_cn.exists():
                print(f"Warning: Data directory not found for {self.crop}/{country}, skipping...")
                continue
            
            # Load yield targets
            yield_file = path_data_cn / f"yield_{self.crop}_{country}.csv"
            if yield_file.exists():
                df_y_cn = pd.read_csv(yield_file)
                df_y_cn = df_y_cn.rename(columns={"harvest_year": KEY_YEAR})
                df_y_cn = df_y_cn[[KEY_LOC, KEY_YEAR, KEY_TARGET]]
                df_y_cn = df_y_cn.dropna(axis=0)
                df_y_cn = df_y_cn[df_y_cn[KEY_TARGET] > 0.0]
                df_y_cn.set_index([KEY_LOC, KEY_YEAR], inplace=True)
                df_y = pd.concat([df_y, df_y_cn], axis=0)
            
            # Load time series data
            for ts_name, ts_cols in TIME_SERIES_INPUTS.items():
                ts_file = path_data_cn / f"{ts_name}_{self.crop}_{country}.csv"
                if not ts_file.exists():
                    # File doesn't exist - skip silently (some features may be optional)
                    continue
                
                try:
                    df_ts = pd.read_csv(ts_file)
                    
                    # Check if required columns exist
                    if KEY_LOC not in df_ts.columns:
                        print(f"Warning: Column '{KEY_LOC}' not found in {ts_file.name}, skipping...")
                        continue
                    if "date" not in df_ts.columns:
                        print(f"Warning: Column 'date' not found in {ts_file.name}, skipping...")
                        continue
                    
                    df_ts["date"] = pd.to_datetime(df_ts["date"], format="%Y%m%d")
                    df_ts[KEY_YEAR] = df_ts["date"].dt.year
                    
                    # Set index - only include columns that exist
                    index_cols = [KEY_LOC, KEY_YEAR, "date"]
                    available_cols = [col for col in index_cols + ts_cols if col in df_ts.columns]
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
            soil_file = path_data_cn / f"soil_{self.crop}_{country}.csv"
            if soil_file.exists():
                df_soil = pd.read_csv(soil_file)
                df_soil = df_soil[[KEY_LOC] + SOIL_PROPERTIES]
                df_soil.set_index([KEY_LOC], inplace=True)
                if "soil" not in dfs_x:
                    dfs_x["soil"] = df_soil
                else:
                    dfs_x["soil"] = pd.concat([dfs_x["soil"], df_soil], axis=0)
            
            location_file = path_data_cn / f"location_{self.crop}_{country}.csv"
            if location_file.exists():
                df_location = pd.read_csv(location_file)
                df_location = df_location[[KEY_LOC] + LOCATION_PROPERTIES]
                df_location.set_index([KEY_LOC], inplace=True)
                if "location" not in dfs_x:
                    dfs_x["location"] = df_location
                else:
                    dfs_x["location"] = pd.concat([dfs_x["location"], df_location], axis=0)
        
        # Note: We don't call align_inputs_and_labels here because we want to load
        # all data first, then align after filtering by split years
        return df_y, dfs_x
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self._df_y)
    
    def __getitem__(self, idx: int) -> Tuple[Dict[str, Any], torch.Tensor, Dict[str, Any]]:
        """
        Get a single sample from the dataset.
        
        Returns:
            Dictionary containing:
            - Static features (scalar values): 'awc', 'bulk_density', 'latitude', 'longitude'
            - Temporal features (numpy arrays): 'tmin', 'tmax', 'tavg', 'prec', 'cwb', 'rad', 'fpar', 'ndvi', 'ssm'
            - 'yield': target value (float)
            - 'adm_id': location ID (str)
            - 'year': year (int)
            - 'dates': dictionary with dates for temporal features
            - 'crop': crop name (str)
            - 'countries': list of countries (list)
        """
        # Get sample index
        loc_id, year = self._df_y.index[idx]
        
        # Ensure year is an integer (pandas might return numpy int64)
        if hasattr(year, 'item'):
            year = year.item()
        year = int(year)
        
        # Start with metadata
        sample = {
            KEY_LOC: loc_id,
            KEY_YEAR: year,
            KEY_TARGET: float(self._df_y.loc[(loc_id, year), KEY_TARGET]),
            'crop': self.crop,
            'countries': self.countries,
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
                
                # Extract temporal features as numpy arrays
                for col in df_loc.columns:
                    sample[col] = df_loc[col].values
                    # Store dates for this feature
                    sample[KEY_DATES][col] = df_loc.index.values
        
        # Convert to tuple format for BaseCropDataset compatibility
        # Extract target and metadata
        y = torch.tensor(sample[KEY_TARGET], dtype=torch.float32)
        extras = {
            'location_id': sample[KEY_LOC],
            'year': sample[KEY_YEAR],
            'crop': sample['crop'],
            'countries': sample['countries'],
            'dates': sample[KEY_DATES]
        }
        
        # Remove metadata from features dict
        x_dict = {k: v for k, v in sample.items() 
                  if k not in [KEY_LOC, KEY_YEAR, KEY_TARGET, KEY_DATES, 'crop', 'countries']}
        
        # Convert numpy arrays to tensors
        x_dict_tensors = {}
        for key, value in x_dict.items():
            if isinstance(value, np.ndarray):
                x_dict_tensors[key] = torch.from_numpy(value).float()
            else:
                x_dict_tensors[key] = torch.tensor(value, dtype=torch.float32)
        
        return x_dict_tensors, y, extras
    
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
                if isinstance(value, torch.Tensor) and value.dim() == 1 and len(value) > max_len:
                    max_len = len(value)
            self._sequence_length = max_len if max_len > 0 else 365  # Default to 365 if no temporal features
        return self._sequence_length
    
    @property
    def num_features(self) -> int:
        """Return the total number of features (static + temporal)."""
        if self._num_features is None:
            # Count all features
            x_dict, y, extras = self[0]
            self._num_features = len(x_dict)
        return self._num_features
    
    @property
    def feature_names(self) -> List[str]:
        """Return list of feature names."""
        if self._feature_names is None:
            # Build feature names from available time series inputs
            feature_names = []
            for ts_name, ts_cols in TIME_SERIES_INPUTS.items():
                if ts_name in self._dfs_x:
                    feature_names.extend(ts_cols)
            self._feature_names = feature_names
        return self._feature_names
    
    def get_split(self, split: str) -> 'CYBenchYieldDataset':
        """
        Get a specific dataset split.
        
        Args:
            split: One of 'train', 'val', 'test'
            
        Returns:
            New CYBenchYieldDataset instance for the requested split
        """
        return CYBenchYieldDataset(
            dataset_name=f"{self.crop}_{'_'.join(self.countries)}",
            root_dir=str(self.root_dir),
            split=split,
            train_years=self.train_years,
            val_years=self.val_years,
            test_years=self.test_years
        )
