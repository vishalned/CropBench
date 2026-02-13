# CropBench Datasets

This document describes each dataset in CropBench, including raw data format, modalities, processing steps, and output format.

---

## CY-Bench Yield Forecasting Dataset

### Raw Data Format

**File Format**: CSV files organized in directory structure:
```
root_dir/
  cybench-data/  (optional subdirectory)
    {crop}/      (e.g., "maize", "wheat")
      {country}/ (e.g., "DE", "FR")
        yield_{crop}_{country}.csv
        soil_{crop}_{country}.csv
        location_{crop}_{country}.csv
        meteo_{crop}_{country}.csv
        fpar_{crop}_{country}.csv
        ndvi_{crop}_{country}.csv
        soil_moisture_{crop}_{country}.csv
```

**Data Structure**:

1. **Yield targets** (`yield_{crop}_{country}.csv`):
   - Columns: `adm_id`, `harvest_year`, `yield`
   - Index: Multi-index `(adm_id, harvest_year)`

2. **Static features**:
   - **Soil** (`soil_{crop}_{country}.csv`): `adm_id`, `awc`, `bulk_density`
   - **Location** (`location_{crop}_{country}.csv`): `adm_id`, `latitude`, `longitude`

3. **Temporal features** (time series with `date` column in format `YYYYMMDD`):
   - **Meteorological** (`meteo_{crop}_{country}.csv`): `adm_id`, `date`, `tmin`, `tmax`, `tavg`, `prec`, `cwb`, `rad`
   - **FPAR** (`fpar_{crop}_{country}.csv`): `adm_id`, `date`, `fpar` (dekadal resolution, ~36 time steps/year)
   - **NDVI** (`ndvi_{crop}_{country}.csv`): `adm_id`, `date`, `ndvi` (dekadal resolution)
   - **Soil moisture** (`soil_moisture_{crop}_{country}.csv`): `adm_id`, `date`, `ssm` (daily resolution, ~365 time steps/year)

### Modalities

- **Static features**: Soil properties (awc, bulk_density), location (latitude, longitude)
- **Temporal features**: 
  - Daily: Meteorological data (tmin, tmax, tavg, prec, cwb, rad), soil moisture (ssm)
  - Dekadal (~10-day): FPAR, NDVI

### Dataset Class Processing

1. **Data Loading**:
   - Reads CSV files for each country
   - (In this simplified wrapper, each dataset instance uses **one country only**, e.g. `maize_DE`)
   - Sets indices as:
     - **1-level index** (`(adm_id,)`): static data (soil, location)
     - **2-level index** (`(adm_id, year)`): yearly data (yields, crop-season metadata)
     - **3-level index** (`(adm_id, year, date)`): temporal time-series data (meteo, FPAR, NDVI, soil moisture)

   Concretely:
   - Yield targets: `df_y.index == (adm_id, year)`  → 2-level
   - Soil / location: `df_soil.index == (adm_id,)`, `df_location.index == (adm_id,)` → 1-level
   - Time series: `df_ts.index == (adm_id, year, date)` → 3-level

2. **Data Alignment** (`align_inputs_and_labels`):
   - Filters yield data to only include `(location, year)` pairs that exist in **ALL** input dataframes
   - Ensures every sample has complete temporal data
   - This step significantly reduces dataset size but ensures data quality

3. **Split Handling**:
   - Splits by years (temporal split): train/val/test
   - Default: 60/20/20 split by years
   - Filters both yield and temporal dataframes by split years

4. **Feature Extraction** (`__getitem__`):
   - Uses the index *level count* to decide how to interpret each dataframe:
     - **1-level index (static)**: values keyed only by `adm_id` are read once per location and reused across years (e.g., soil, latitude/longitude).
     - **2-level index (yearly)**: values keyed by `(adm_id, year)` are specific to a location-year pair (e.g., yields, season metadata).
     - **3-level index (temporal)**: values keyed by `(adm_id, year, date)` are time series; each column is extracted as a NumPy array over the time axis for that `(adm_id, year)`.
   - All scalar / 1D NumPy arrays are converted to PyTorch tensors for you.
   - Handles missing data gracefully (skips if not available).

5. **Optional Crop-Season Preprocessing** (`preprocess_raw_data`):
   - By default, temporal features are exposed as **raw daily (or native) time series**, e.g. ~365 daily steps for meteo and soil moisture.
   - Calling `preprocess_raw_data` on a dataset instance:
     - Uses the crop calendar (`crop_calendar_*.csv`) to compute a **season window** defined by:
       - `sos_date` (start of season), `eos_date` (end of season),
       - `cutoff_date` (forecast date, e.g. "middle-of-season"),
       - `season_window_length` (in days, including spin-up).
     - Interpolates all temporal indicators so that each `(adm_id, year)` has a **fixed-length window** ending at `cutoff_date`.
     - Optionally aggregates to **weekly** (`"week"`) or **dekadal** (`"dekad"`) resolution.
     - Optionally trims the window to at most 365 days.
     - Replaces the raw per-source time series (`meteo`, `fpar`, `ndvi`, `soil_moisture`) with a single combined time series under an internal key, while keeping:
       - Static (1-level) and yearly (2-level) data unchanged.

   Example (for maize in Germany):
   ```python
   from cropbench.datasets import CYBenchYieldDataset

   ds_raw = CYBenchYieldDataset("maize_DE", root_dir="/path/to/cybench", split="train")
   print("Raw sequence length (max):", ds_raw.sequence_length)  # ~365 daily steps

   ds_proc = CYBenchYieldDataset("maize_DE", root_dir="/path/to/cybench", split="train")
   ds_proc.preprocess_raw_data(
       aggregate_time_series_to="dekad",  # or "week", or None for daily
       max_season_window_length=None,     # infer from crop calendar
       trim_to_365=True,                  # enforce <= 365 days
   )
   print("Preprocessed sequence length (max):", ds_proc.sequence_length)
   ```
   - After preprocessing, **all temporal features share the same sequence length** (after interpolation + aggregation + trimming), which is what `sequence_length` exposes.

### Output Format

Returns tuple: `(x_dict, y, extras)`

- **`x_dict`**: Dictionary of feature tensors
  - Static features: Scalar tensors (e.g., `'awc': tensor(16.5130)`)
  - Temporal features: 1D array tensors (e.g., `'tmin': tensor([-5.9890, -14.0000, ...])`)
  - Keys: `'awc'`, `'bulk_density'`, `'latitude'`, `'longitude'`, `'tmin'`, `'tmax'`, `'tavg'`, `'prec'`, `'cwb'`, `'rad'`, `'fpar'`, `'ndvi'`, `'ssm'`

- **`y`**: Yield target as scalar tensor (float32)

- **`extras`**: Dictionary with metadata
  - `'location_id'`: Location ID (str)
  - `'year'`: Year (int)
  - `'crop'`: Crop name (str)
  - `'countries'`: List of countries (list)
  - `'dates'`: Dictionary mapping feature names to date arrays (for temporal features)

**Example**:
```python
# Example for maize_DE (raw daily data)
ds = CYBenchYieldDataset("maize_DE", root_dir="/path/to/cybench", split="train")
x_dict, y, extras = ds[0]

print(type(x_dict["tmin"]), x_dict["tmin"].shape)  # e.g. torch.Size([365])
print(type(y), y.shape)                            # scalar tensor
print(extras["location_id"], extras["year"])
```

---

## Swiss Yield Mapping Dataset (Perich et al.)

### Raw Data and Preprocessing

**Source**: External repo `external_code/Data_Code_Yieldmapping_MS` from:

> Perich et al. (2022), "Pixel-based yield mapping and prediction from Sentinel-2
> using spectral indices and neural networks".

The upstream pipeline:

- `01_Preprocess_data/01_Setup_Data.py`:
  - Reads `*_covariates_tot.csv`, `*_yield_tot.csv`, `*_meteo_tot.csv` from
    `cloudy_data`.
  - Produces cloud-filtered `cloud_free` versions (S2 SCL classes 4, 5, 6).
- `02_Split_Datasets_TrainTest.py`:
  - For each year (2017–2021), creates 80/20 train/test splits on **pixels**
    (`coord_id`), stratified by field (`FID`).
- `03_Make_Datasets.py`:
  - Uses those splits to write per-year, per-crop `*_covariates_train/test.csv`
    and `*_yield_train/test.csv` in `cloud_free/yearly_train_test_sets`.
- `14_make_tot_yearly_datasets.py`:
  - Concatenates the per-year train and test covariates/yields into
    `cloud_free/yearly_train_test_sets/combined/{year}_{crop}_covariates_tot.csv`
    and `{year}_{crop}_yield_tot.csv`.

The CropBench preprocessing script:

- `cropbench/utils/preprocess_yieldmapping_switzerland.py`:
  - Reads the **cloud-free yearly combined** CSVs from:
    `external_code/Data_Code_Yieldmapping_MS/cloud_free/yearly_train_test_sets/combined`.
  - Concatenates all years 2017–2021 for a given crop (`ww` or `cereals`).
  - Groups by `coord_id` (pixel) and sorts by `date`.
  - Selects feature columns:
    - Sentinel-2 bands: `B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12`.
    - Optionally additional meteo channels if `--include-weather` is set.
  - Computes per-pixel sequence lengths (number of usable S2 scenes in the
    season) and pads to a global maximum `T_max` across all years (e.g. 41 for
    WW).
  - Writes:
    - `data/yieldmapping_ww_timeseries.npz` / `data/yieldmapping_cereals_timeseries.npz`
      with `X: (N, T_max, F)` and metadata arrays.
    - `data/yieldmapping_ww_targets.csv` / `data/yieldmapping_cereals_targets.csv`
      with one row per pixel-year.

### Modalities and Sample Definition

- **Spatial unit**: Pixel (`coord_id`), with coordinates `x_coord, y_coord`.
- **Field grouping**: `FID` (e.g. `2019_P24`) groups pixels into fields, but
  training is done at pixel level.
- **Temporal coverage**:
  - Only the **growing season** is kept (e.g. roughly March–July), not the full
    calendar year.
  - After cloud filtering, each pixel has ~8–11 usable S2 scenes per year;
    across all years, the global `T_max` is 41 in the NPZ.
- **Features per timestep**:
  - Sentinel-2 L2A reflectance bands: `B02, B03, B04, B05, B06, B07, B08,
    B8A, B11, B12`.
  - Optionally aggregated meteorological features (e.g. `cum_rain`,
    `avg_temp`) if included in preprocessing.

### Dataset Class Processing

The `YieldMappingDataset` is a thin wrapper around the NPZ/CSV pair:

1. **Data loading**:
   - Loads `X` from the NPZ as a float32 tensor of shape `(N, T_max, F)`.
   - Stores any additional 1D arrays (e.g. `coord_id`, `FID`, `harvest_year`,
     `crop`, `seq_length`) and exposes them through `extras`.
   - Loads the targets CSV and extracts the `yield` column as a regression
     target.

2. **Sample semantics**:
   - One sample = one **pixel-year** (`coord_id`, `harvest_year`).
   - `x` returned by `__getitem__` has shape `(T_max, F)` and is **padded** in
     time; the per-sample actual sequence length is:
     - `extras["seq_length"]` when present in the NPZ.

3. **Splits**:
   - The provided NPZ/CSV contain **all years pooled together**.
   - Train/val/test splits are left to the user (e.g., by filtering on
     `harvest_year` and/or random splits over pixels).
   - To mimic the upstream per-year RNN experiments, you can:
     - Filter to a single year (e.g. 2017) and then create your own 80/20
       pixel-level split (stratified by `FID` if desired).

4. **Output format**:
   - `__getitem__(idx)` returns `(x, y, extras)`:
     - `x`: `(T_max, F)` time-series tensor (padded).
     - `y`: scalar tensor (float32 yield).
     - `extras`: dictionary with pixel/year metadata and any NPZ metadata
       arrays (e.g. `coord_id`, `FID`, `harvest_year`, `crop`, `seq_length`).

### Example

```python
from cropbench.datasets import YieldMappingConfig, YieldMappingDataset

cfg = YieldMappingConfig(
    npz_path="data/yieldmapping_ww_timeseries.npz",
    targets_csv_path="data/yieldmapping_ww_targets.csv",
    target_column="yield",
)
ds = YieldMappingDataset(cfg)

print("N, T, F:", len(ds), ds.sequence_length, ds.num_features)

x, y, extras = ds[0]
print("x shape:", x.shape)              # (T_max, F)
print("y:", y.item())                  # scalar yield
print("coord_id:", extras["coord_id"])
print("year:", extras["harvest_year"])
print("seq_length (if available):", extras.get("seq_length"))
```

This representation is suitable for RNNs, 1D CNNs, or Transformers:

- Use `ds.sequence_length` as the **padded length**.
- Use `extras["seq_length"]` (if present) to build attention masks and ignore
  padded positions in variable-length models.

---

## BreizhCrop Classification Dataset

### Raw Data Format

**File Format**: HDF5 files (`.h5`) managed by the `breizhcrops` package

**Data Structure**:
- Stored in HDF5 format with time series data
- Organized by regions: `frh01`, `frh02`, `frh03`, `frh04`
- Each sample contains:
  - Time series: Sentinel-2 L2A data (45 time steps, 13 spectral bands)
  - Label: Crop type (13 classes)

### Modalities

- **Satellite imagery**: Sentinel-2 L2A time series
  - Sequence length: 45 time steps
  - Features: 13 spectral bands
  - Spatial resolution: Pixel-level (agricultural parcels)

### Dataset Class Processing

1. **Wrapper Approach**:
   - Uses the existing `breizhcrops.BreizhCrops` dataset class
   - Combines multiple regions using `torch.utils.data.ConcatDataset`

2. **Split Convention**:
   - Train: `frh01` + `frh02` (combined)
   - Val: `frh03`
   - Test: `frh04`

3. **Data Access**:
   - Delegates to underlying `breizhcrops` implementation
   - No additional processing beyond combining regions

### Output Format

Returns tuple: `(x_tensor, y_label, extras)`

- **`x_tensor`**: Time series tensor of shape `(45, 13)`
  - 45 time steps (sequence length)
  - 13 spectral bands (features)

- **`y_label`**: Crop type label as integer tensor (0-12)
  - 13 classes: barley, wheat, rapeseed, corn, fodder, fallow, misc., orchards, cereals, perm. meadow, sprotein crops, temp. meadows, vegetables

- **`extras`**: Dictionary with `'field_id'` key

**Example**:
```python
x = tensor([[0.123, 0.456, ...], [...], ...])  # shape: (45, 13)
y = tensor(5)  # label: 5 (e.g., "fallow")
extras = {'field_id': 'some_field_id'}
```

---

## Africa Crop Type Mapping Dataset

### Raw Data Format

**File Format**: NPZ files (NumPy compressed arrays) and CSV files

**Directory Structure**:
```
root_dir/
  {country}/  (e.g., "ghana", "southsudan")
    list_eval_partition.csv
    npy/
      {country}_{location_id:06d}.npz
    truth/
      {country}_{location_id:06d}.npz
    s1/
      s1_{country}_{location_id:06d}.json
    s2/
      s2_{country}_{location_id:06d}.json
    planet/
      planet_{country}_{location_id:06d}.json
```

**Data Structure**:

1. **Split information** (`list_eval_partition.csv`):
   - Columns: `id`, `partition` (0=train, 1=val, 2=test)

2. **Input data** (`npy/{country}_{id}.npz`):
   - Keys: `'s1'`, `'s2'`, `'planet'`
   - Shapes: `(C, H, W, T)` where:
     - `C`: Channels (S1: 3, S2: 10, Planet: 4)
     - `H, W`: Spatial dimensions (variable, padded to 256)
     - `T`: Time steps (variable, padded to 256)

3. **Labels** (`truth/{country}_{id}.npz`):
   - Key: `'truth'`
   - Shape: `(H, W)` - semantic segmentation map

4. **Metadata** (JSON files):
   - Date information for each satellite modality

### Modalities

- **Sentinel-1 (S1)**: SAR data
  - 3 bands: VV, VH, RATIO
  - Temporal resolution: Variable

- **Sentinel-2 (S2)**: Multispectral imagery
  - 10 bands: Blue, Green, Red, Red Edge 1-4, NIR, SWIR1, SWIR2
  - Temporal resolution: Variable
  - Additional calculated bands: NDVI, GCVI

- **Planet**: High-resolution imagery
  - 4 bands: Blue, Green, Red, NIR
  - Temporal resolution: Variable
  - Additional calculated bands: NDVI, GCVI
  - Spatial resolution: 212x212 (or resized to 64x64)

### Dataset Class Processing

1. **Data Loading**:
   - Reads split information from CSV
   - Filters samples by partition (train/val/test)

2. **Feature Extraction** (`_get_input`):
   - Loads NPZ file with satellite imagery
   - **Planet processing**: Resizes or center-crops to consistent dimensions
   - **Band calculation**: Computes NDVI and GCVI for S2 and Planet
   - **Normalization**: Applies country-specific mean/std normalization per band
   - **Padding**: Pads temporal dimension to `GRID_SIZE` (256) for consistent shape

3. **Label Processing** (`_get_label`):
   - Loads truth NPZ file
   - Returns semantic segmentation map

### Output Format

Returns tuple: `(x_dict, y_map, extras)`

- **`x_dict`**: Dictionary with keys `'s1'`, `'s2'`, `'planet'`
  - Each value: Tensor of shape `(C, H, W, T)`
    - `C`: Channels (S1: 3+0=3, S2: 10+2=12, Planet: 4+2=6 after adding NDVI/GCVI)
    - `H, W`: 64x64 (spatial dimensions)
    - `T`: 256 (padded temporal dimension)

- **`y_map`**: Crop type label map
  - Shape: `(H, W)` = `(64, 64)`
  - Integer labels: 0-3 (4 crop classes)
  - Classes vary by country:
    - Ghana: groundnut, maize, rice, soya bean
    - South Sudan: sorghum, maize, rice, groundnut

- **`extras`**: Dictionary with `'location_id'` key

**Example**:
```python
x_dict = {
    's1': tensor([...]),    # shape: (3, 64, 64, 256)
    's2': tensor([...]),    # shape: (12, 64, 64, 256)
    'planet': tensor([...]) # shape: (6, 64, 64, 256)
}
y_map = tensor([[...], [...]])  # shape: (64, 64), values 0-3
extras = {'location_id': 12345}
```

---

## PEP725 + OpenMeteo Phenology Time-Series Dataset

This dataset family is implemented by `PhenologyTimeSeriesDataset` and is designed
for **time-to-event phenology prediction** (e.g. day-of-year of a BBCH stage)
using meteorological time series.

The first concrete instance you created is **maize phenology in Germany**
based on PEP725 Zea mays observations and OpenMeteo weather.

### Raw Data Format

`PhenologyTimeSeriesDataset` is *generic* and expects preprocessed data in two files:

1. **Time-series features** (`.npz`):

   - Path: user-defined (e.g. `data/maize_de_meteo.npz`)
   - Required key:
     - `X`: NumPy array of shape `(N, T, F)` where:
       - `N`: number of site-year samples
       - `T`: sequence length (e.g. number of days in the season)
       - `F`: number of features per time step (e.g. 2 for temperature + daylight)
   - Optional keys (all 1D arrays of length `N`):
     - `field_id`: site / station identifier
     - `year`: year of the phenological season
     - `lat`, `lon`: latitude / longitude of the location
     - `crop_name`: crop label (e.g. `"Zea mays"`)
     - any other metadata; these will be exposed via `extras`.

2. **Phenology labels / metadata** (`.csv`):

   - Path: user-defined (e.g. `data/maize_de_phenology.csv`)
   - Must contain one row per sample (N rows total) and at least:
     - `target_doy` (or another column specified via `target_column`):
       day-of-year (1–365/366) of the target phenological stage.
   - Can contain any additional columns (e.g. `field_id`, `year`, `lat`, `lon`,
     `crop_name`, `bbch_code`); these are passed through to `extras`.

For your **maize in Germany** use case, these files are created by the helper script
`cropbench/utils/preprocess_pep725_maize_to_phenology.py`, which:

- Reads PEP725 Zea mays observations for Germany (species code 440, subgroup 0).
- Selects BBCH 51 as the target stage and converts its day-of-year to `target_doy`.
- Restricts to years where OpenMeteo data was downloaded (1980–2024).
- Loads daily OpenMeteo time series:
  - `temperature_2m_mean`
  - `daylight_duration`
- Aligns phenology labels and weather for each `(station, year)` and discards
  any samples where weather is missing.
- Writes:
  - `data/maize_de_meteo.npz` with `X` (N, 365, 2) and metadata arrays.
  - `data/maize_de_phenology.csv` with `target_doy` and metadata columns.

### Modalities

- **Temporal features (X)**:
  - Example: daily meteorological variables such as mean temperature and
    daylight duration over the crop season.
  - Shape: `(T, F)` per sample, typically `T = 365`, `F = 2` in the maize case.

- **Target (y)**:
  - Scalar regression target (e.g. DOY of a BBCH stage).
  - For maize: `target_doy` corresponding to BBCH 51 (e.g. tasseling / heading).

### Dataset Class Processing

1. **Data Loading**:

   - Loads `X` from the `.npz` file and converts it to a tensor of shape
     `(N, T, F)`.
   - Stores any additional 1D arrays from the `.npz` (e.g. `field_id`, `year`,
     `lat`, `lon`, `crop_name`) for use as metadata.
   - Loads the CSV into a Pandas DataFrame and extracts the `target_column`
     (default: `target_doy`) as a float32 tensor `y` of shape `(N,)`.
   - Verifies that the number of rows in the CSV matches `N` in `X`.

2. **Indexing (`__getitem__`)**:

   - Returns a dictionary-style sample for index `i`:
     - `x`: time series tensor `X[i]` with shape `(T, F)`.
     - `y`: scalar tensor with the target value.
     - `extras`: metadata dictionary combining:
       - All non-target columns from the CSV row `i`.
       - All 1D metadata arrays from the `.npz` entry `i`.

3. **Shape / meta properties**:

   - `sequence_length`: returns `T`.
   - `num_features`: returns `F`.
   - `num_classes`: fixed to `1` (regression) so generic training loops can use it.

### Output Format

Returns tuple: `(x, y, extras)`

- **`x`**: Time series tensor of shape `(T, F)`:
  - For maize example: `(365, 2)` with daily:
    - `temperature_2m_mean`
    - `daylight_duration`

- **`y`**: Scalar regression target:
  - For maize example: `target_doy` (DOY of BBCH 51).

- **`extras`**: Dictionary with metadata:
  - Typical keys: `field_id`, `year`, `lat`, `lon`, `crop_name`, `bbch_code`
  - Plus any additional 1D arrays from the `.npz`.

**Example**:
```python
x = tensor([[ 1.2, 10.5],
            [ 1.3, 10.6],
            ...])  # shape: (365, 2)
y = tensor(145.)  # e.g. DOY 145 for BBCH 51
extras = {
    'field_id': 1234,
    'year': 2005,
    'lat': 52.1,
    'lon': 8.6,
    'crop_name': 'Zea mays',
    'bbch_code': 51,
}
```

---

## Common Interface

All datasets inherit from `BaseCropDataset` and implement:

- `__len__()`: Returns number of samples
- `__getitem__(idx)`: Returns `(x, y, extras)` tuple
- `num_classes`: Property returning number of classes
- `sequence_length`: Property returning temporal sequence length
- `num_features`: Property returning number of features per time step

The exact format of `x`, `y`, and `extras` varies by dataset as described above.
