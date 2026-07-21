# CropBench Datasets

This document provides a comprehensive specification for each dataset included in CropBench, detailing the task formulation, raw data format, multi-modal features, preprocessing steps, and standardized output interfaces.

---

## Table of Contents

- [1. Dataset Summary Table](#1-dataset-summary-table)
- [2. CY-Bench Yield Forecasting Dataset](#2-cy-bench-yield-forecasting-dataset)
- [3. Swiss Yield Mapping Dataset (Perich et al.)](#3-swiss-yield-mapping-dataset-perich-et-al)
- [4. BreizhCrop Crop Type Classification Dataset](#4-breizhcrop-crop-type-classification-dataset)
- [5. PEP725 + OpenMeteo Maize Phenology Dataset](#5-pep725--openmeteo-maize-phenology-dataset)
- [6. YieldSAT Crop Yield Dataset](#6-yieldsat-crop-yield-dataset)
- [7. CropHarvest Land Cover & Crop Dataset](#7-cropharvest-land-cover--crop-dataset)
- [8. Common Interface & Data Conventions](#8-common-interface--data-conventions)

---

## 1. Dataset Summary Table

| Dataset | Primary Task | Target Variable | Modalities & Sensors | Spatial / Temporal Resolution | Metric | Default Split |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CY-Bench** | Crop Yield Forecasting | Region yield (t/ha) | Meteo, FPAR, NDVI, SSM, Soil, Location | NUTS-3 level; Daily / Dekadal (~365 days) | RMSE, $R^2$ | Temporal (by Year, 60/20/20) |
| **Swiss Yield Mapping** | Pixel Yield Mapping | Field pixel yield | Sentinel-2 L2A (10 bands), Meteo | 10m pixel; ~8–11 cloud-free S2 scenes/year | RMSE, MAE | Pooled pixels / Year split |
| **BreizhCrop** | Crop Type Classification | 13 crop classes | Sentinel-2 L2A (13 bands) | Parcel level; 45 time steps | Accuracy, Top-k Acc | Spatial region (FRH01-02/03/04) |
| **Maize Phenology** | Time-to-Event Regression | Target DOY (BBCH 51) | OpenMeteo (Mean Temp, Daylight) | Station level; 365 daily steps | RMSE, MAE | Station / Temporal split |
| **YieldSAT** | Crop Yield Prediction | Farm / Pixel yield | Sentinel-2, Weather, DEM, Soil, Coords | Farm/Pixel level; 24 time steps | RMSE, $R^2$ | Year split / Region split |
| **CropHarvest** | Crop Classification | Binary / Multi-class | Sentinel-1 SAR, Sentinel-2, Meteo, Elevation, NDVI | Global point level; 12 monthly steps | Accuracy, F1 | Spatial / Dataset split |

---

## 2. CY-Bench Yield Forecasting Dataset

### Raw Data Format

**File Format**: CSV files organized in directory structure per crop/country:
```
root_dir/
  cybench-data/
    {crop}/      # e.g., "maize", "wheat"
      {country}/ # e.g., "DE", "FR"
        yield_{crop}_{country}.csv
        soil_{crop}_{country}.csv
        location_{crop}_{country}.csv
        meteo_{crop}_{country}.csv
        fpar_{crop}_{country}.csv
        ndvi_{crop}_{country}.csv
        soil_moisture_{crop}_{country}.csv
```

**Data Structure & Index Levels**:
- **Yield targets** (`yield_{crop}_{country}.csv`): 2-level index `(adm_id, harvest_year)` $\rightarrow$ `yield`
- **Static features**: 1-level index `(adm_id)` $\rightarrow$ `soil_{crop}_{country}.csv` (`awc`, `bulk_density`), `location_{crop}_{country}.csv` (`latitude`, `longitude`)
- **Temporal features**: 3-level index `(adm_id, harvest_year, date)` with `date` as `YYYYMMDD`:
  - `meteo`: daily (`tmin`, `tmax`, `tavg`, `prec`, `cwb`, `rad`)
  - `fpar`, `ndvi`: dekadal (~10-day resolution, ~36 steps/year)
  - `soil_moisture`: daily (`ssm`)

### Dataset Processing & Crop Calendar Preprocessing

1. **Alignment**: Filters yield data to include `(location, year)` tuples present across all modal CSVs.
2. **Splitting**: Temporal split based on crop years (default 60/20/20 train/val/test).
3. **Optional Crop-Season Preprocessing** (`preprocess_raw_data`):
   - Uses `crop_calendar_*.csv` to define growing window parameters (`sos_date`, `eos_date`, `cutoff_date`, `season_window_length`).
   - Interpolates daily/dekadal time series to a uniform sequence length ending at `cutoff_date`.
   - Optionally aggregates to weekly (`"week"`) or dekadal (`"dekad"`) resolution.

### Output Interface

Returns tuple `(x_dict, y, extras)`:
- `x_dict`: Dict of scalar tensors (static) and 1D arrays (temporal features time-last).
- `y`: Yield target as scalar `torch.float32`.
- `extras`: Metadata dictionary containing `'location_id'`, `'year'`, `'crop'`, `'countries'`, and `'dates'`.

```python
from cropbench.datasets import CYBenchYieldDataset

ds = CYBenchYieldDataset("maize_DE", root_dir="/path/to/cybench", split="train")
x_dict, y, extras = ds[0]

print("Temporal feature shape:", x_dict["tmin"].shape)  # torch.Size([365])
print("Yield target:", y.item())
print("Location & Year:", extras["location_id"], extras["year"])
```

---

## 3. Swiss Yield Mapping Dataset (Perich et al.)

### Raw Data & Preprocessing

**Source**: Adapted from Perich et al. (2022), *"Pixel-based yield mapping and prediction from Sentinel-2 using spectral indices and neural networks"*.

Processed via `cropbench/utils/preprocess_yieldmapping_switzerland.py`:
- Reads cloud-filtered Sentinel-2 L2A surface reflectance CSVs (SCL classes 4, 5, 6).
- Concatenates growing season observations (2017–2021) for winter wheat (`ww`) or cereals.
- Groups by pixel (`coord_id`) and pads to maximum global sequence length $T_{\text{max}} = 41$.
- Generates `.npz` file containing feature array $X \in \mathbb{R}^{N \times T_{\text{max}} \times F}$ and targets `.csv`.

### Output Interface

Returns tuple `(x, y, extras)`:
- `x`: Tensor of shape $(T_{\text{max}}, F)$ containing 10 Sentinel-2 bands (`B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12`) + optional weather channels.
- `y`: Scalar yield regression target.
- `extras`: Dict with `'coord_id'`, `'FID'`, `'harvest_year'`, `'crop'`, and `'seq_length'`.

```python
from cropbench.datasets import YieldMappingDataset

ds = YieldMappingDataset(
    npz_path="data/yieldmapping_ww_timeseries.npz",
    targets_csv_path="data/yieldmapping_ww_targets.csv",
    target_column="yield",
)
x, y, extras = ds[0]
print("x shape:", x.shape)        # (T_max, F)
print("Actual seq_length:", extras["seq_length"])
```

---

## 4. BreizhCrop Crop Type Classification Dataset

### Raw Data Format

- **File Format**: HDF5 (`.h5`) files managed via `breizhcrops`.
- **Coverage**: 4 regional departments in Brittany, France (`frh01`, `frh02`, `frh03`, `frh04`).
- **Modalities**: Sentinel-2 L2A time series of length 45 across 13 spectral bands.
- **Labels**: 13 crop type classes (barley, wheat, rapeseed, corn, fodder, fallow, etc.).

### Dataset Partitioning

- **Train**: `frh01` + `frh02` (combined via `ConcatDataset`)
- **Validation**: `frh03`
- **Test**: `frh04`

### Output Interface

Returns tuple `(x, y, extras)`:
- `x`: Tensor of shape $(45, 13)$ (time steps $\times$ spectral bands).
- `y`: Classification target integer scalar $\in [0, 12]$.
- `extras`: Dict containing `'field_id'`.

```python
from cropbench.datasets import BreizhCropDataset

ds = BreizhCropDataset(split="train", root_dir="./data/breizhcrop")
x, y, extras = ds[0]
print("Time series shape:", x.shape) # (45, 13)
print("Crop class label:", y.item())
```

---

## 5. PEP725 + OpenMeteo Maize Phenology Dataset

### Raw Data Format

Pairs PEP725 station phenology records with daily OpenMeteo meteorological reanalysis:
- `X`: NumPy array $(N, 365, F)$ in `data/maize_de_meteo.npz` (mean temperature and daylight duration).
- `y`: CSV `data/maize_de_phenology.csv` containing `target_doy` for BBCH stage 51 (male inflorescence emergence / tasseling).

### Output Interface

Returns tuple `(x, y, extras)`:
- `x`: Tensor $(365, 2)$ daily temperature and daylight sequence.
- `y`: Scalar float tensor representing target Day-of-Year.
- `extras`: Metadata dict containing `'field_id'`, `'year'`, `'lat'`, `'lon'`, `'crop_name'`, and `'bbch_code'`.

```python
from cropbench.datasets import PhenologyTimeSeriesDataset

ds = PhenologyTimeSeriesDataset(
    npz_path="data/maize_de_meteo.npz",
    csv_path="data/maize_de_phenology.csv",
    target_column="target_doy",
)
x, y, extras = ds[0]
print("Weather sequence shape:", x.shape) # (365, 2)
print("Observed tasseling DOY:", y.item())
```

---

## 6. YieldSAT Crop Yield Dataset

### Raw Data & Modalities

Multi-modal dataset stored in NetCDF format (`merge_s2-soil-dem-weather-coords.nc`) containing Sentinel-2 optical bands, ERA5 weather reanalysis, SoilGrids properties, DEM elevation parameters, and spatial coordinates:
- **Sentinel-2**: 12 bands (`B01, B02, B03, B04, B05, B06, B07, B08, B09, B11, B12, B8A`).
- **Weather**: 4 bands (`temp_mean`, `temp_max`, `temp_min`, `total_prec`).
- **DEM**: 5 bands (`aspect`, `curvature`, `dem`, `slope`, `twi`).
- **Soil**: SoilGrids chemical/physical properties across 6 soil depth layers ($0-5\text{cm}$ to $100-200\text{cm}$).
- **Coordinates**: 3 spatial coordinate bands (`coord_x`, `coord_y`, `coord_z`).

### Dataset Partitioning

Supports both temporal year-based splits (`split_strategy="by_year"`) and spatial farm-region splits (`split_strategy="by_region"`).

### Output Interface

Returns tuple `(x_dict, y, extras)`:
- `x_dict`: Dict mapping feature grouping names (`'sentinel2'`, `'weather'`, `'dem'`, `'soil'`, `'coords'`) to tensors of shape $(F_{\text{group}}, 24)$.
- `y`: Crop yield target as scalar tensor `torch.float32`.
- `extras`: Dict containing `'date'`, `'dates'`, `'index'`, `'crop'`, `'year'`, `'farm_identifier'`, `'country'`, `'seeding_date'`, and `'harvesting_date'`.

```python
from cropbench.datasets import YieldSATDataset

ds = YieldSATDataset(root="./data/yieldsat", country="Spain", split="train")
x_dict, y, extras = ds[0]
print("Sentinel-2 tensor shape:", x_dict["sentinel2"].shape) # (12, 24)
print("Yield target:", y.item())
```

---

## 7. CropHarvest Land Cover & Crop Dataset

### Raw Data & Modalities

Global agricultural point dataset backed by TorchGeo. Integrates Sentinel-1 SAR, Sentinel-2 multispectral imagery, ERA5 weather, elevation, and NDVI time series:
- **Sentinel-1**: `VV`, `VH` SAR polarization bands.
- **Sentinel-2**: 11 surface reflectance bands (`B2`–`B12`).
- **Meteo**: `temperature_2m`, `total_precipitation`.
- **Topography**: `elevation`, `slope`.
- **Vegetation**: `NDVI`.

### Output Interface

Returns tuple `(x_dict, y, extras)`:
- `x_dict`: Dict mapping feature groups (`'sentinel1'`, `'sentinel2'`, `'meteo'`, `'elevation'`, `'ndvi'`) to tensors of shape $(F_{\text{group}}, 12)$.
- `y`: Classification label integer tensor.
- `extras`: Dict containing `'date'`, `'feature_names'`, and `'feature_groupings'`.

```python
from cropbench.datasets import CropHarvestDataset

ds = CropHarvestDataset(root_dir="./data/cropharvest", country="Kenya", split="train")
x_dict, y, extras = ds[0]
print("Sentinel-2 time series shape:", x_dict["sentinel2"].shape) # (11, 12)
print("Crop label:", y.item())
```

---

## 8. Common Interface & Data Conventions

All CropBench dataset classes extend `BaseCropDataset` and guarantee the standard interface:

1. **`__getitem__(idx)` API**: Always returns a 3-tuple `(x, y, extras)`.
2. **Metadata Properties**:
   - `len(dataset)`: Total sample count $N$.
   - `dataset.sequence_length`: Number of temporal timesteps $T$.
   - `dataset.num_features`: Number of input features per timestep $F$.
   - `dataset.num_classes`: Number of target classes (returns `1` for regression tasks).
3. **Time-Last Tensor Convention**:
   For temporal aggregation wrappers (`TemporalAggregationDataset`), 3D/4D tensors store the time dimension last (e.g. $(F, T)$ or $(C, H, W, T)$), with date integer arrays `YYYYMMDD` stored in `extras["dates"]`.
