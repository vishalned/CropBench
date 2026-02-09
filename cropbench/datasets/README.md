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
   - Combines data from multiple countries if specified (e.g., `maize_DE_FR`)
   - Sets multi-index: `(adm_id, year)` for yield, `(adm_id)` for static, `(adm_id, year, date)` for temporal

2. **Data Alignment** (`align_inputs_and_labels`):
   - Filters yield data to only include `(location, year)` pairs that exist in **ALL** input dataframes
   - Ensures every sample has complete temporal data
   - This step significantly reduces dataset size but ensures data quality

3. **Split Handling**:
   - Splits by years (temporal split): train/val/test
   - Default: 60/20/20 split by years
   - Filters both yield and temporal dataframes by split years

4. **Feature Extraction** (`__getitem__`):
   - **Static features** (1-level index): Extracted as scalar values per location
   - **Yearly features** (2-level index): Extracted as scalar values per (location, year)
   - **Temporal features** (3-level index): Extracted as numpy arrays (then converted to tensors)
   - Handles missing data gracefully (skips if not available)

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
x_dict = {
    'awc': tensor(16.5130),
    'tmin': tensor([-5.9890, -14.0000, ...]),  # shape: (365,)
    'fpar': tensor([0.0000, 6.1431, ...]),     # shape: (36,)
    ...
}
y = tensor(8.9900)
extras = {
    'location_id': 'DE111',
    'year': 2005,
    'dates': {'tmin': array([...]), 'fpar': array([...]), ...}
}
```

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

## Common Interface

All datasets inherit from `BaseCropDataset` and implement:

- `__len__()`: Returns number of samples
- `__getitem__(idx)`: Returns `(x, y, extras)` tuple
- `num_classes`: Property returning number of classes
- `sequence_length`: Property returning temporal sequence length
- `num_features`: Property returning number of features per time step

The exact format of `x`, `y`, and `extras` varies by dataset as described above.
