# CropBench – Overview (2025)

CropBench is a collection of curated crop forecasting / yield mapping datasets plus baseline models and preprocessing utilities. It standardizes:

- **Dataset APIs** around `(x, y, extras)`,
- **Temporal / spatial wrappers** for calendar‑aligned aggregation and pixel‑level views,
- **Naive baselines** (RF / XGBoost / GDD / linear trend) wired through a single training script,
- **Normalization** based on per‑dataset statistics saved to JSON.

For detailed per‑dataset documentation, see `cropbench/datasets/README.md`.

---

## 1. Quickstart

### 1.1 Install and setup

Use your preferred environment manager; in brief:

```bash
conda create -n cropbench python=3.11
conda activate cropbench
pip install -e .
```

Make sure you have downloaded and preprocessed at least one dataset (see `cropbench/datasets/README.md` and the scripts in `cropbench/utils/`).

### 1.2 Run a naive baseline

All non‑deep baselines share a single entrypoint:

```bash
python train_naive.py experiment=yieldmapping_switzerland/rf
```

- `train_naive.py` uses Hydra with `configs/config.yaml` as the root.
- Experiments live under `configs/experiment/...` and select:
  - a dataset (`configs/dataset/*.yaml`),
  - a model (`configs/model/*.yaml`),
  - preprocessing options (spatial flattening, temporal aggregation, normalization),
  - and a `model_type` (`matrix`, `sequence`, or `year_trend`) that controls how `(x, y, extras)` are adapted to the model.

You can define additional experiments by adding new YAMLs under `configs/experiment/` and pointing them at existing dataset/model configs.

---

## 2. Generic processing wrappers

This section summarizes the common wrappers and conventions that apply across datasets, adapted from the detailed change log.

### 2.1 Spatial flattening (patch → pixels)

Module: `cropbench/datasets/processing/spatial.py`

- **`SpatialFlatteningDataset`**
  - Wraps a dataset that returns `(x_dict, y, extras)` where each `x_dict[key]` has shape `(C, H, W, T)`.
  - Reinterprets the index space so each **pixel** becomes a sample.
  - Returns:
    - `x_dict_flat[key]` shaped `(C, T)` (time last),
    - scalar `y`,
    - `extras` including the original index, row/col, etc.
  - Use this for **Africa Crop Type Mapping** when you need pixel‑level samples instead of patches.

### 2.2 Temporal aggregation (calendar‑aligned)

Module: `cropbench/datasets/processing/temporal.py`

- **`TemporalAggregationDataset`**
  - Wraps any dataset that returns `(x, y, extras)` and exposes **dates** in `extras["dates"]`:
    - A 1D array of `YYYYMMDD` integers, or
    - A dict of such arrays per modality.
  - Assumes **time‑last** tensors:
    - `(C, T)`, `(F, T)` or `(C, H, W, T)`.
  - Aggregates into calendar buckets:
    - **`freq`**: `'weekly'`, `'biweekly'`, `'monthly'`, `'dekad'`, or `None`.
    - **`strategy`**: `'mean'`, `'max'`, `'min'`, `'sum'`, `'median'` (default `'mean'`).
  - Empty buckets are filled with zeros.

This wrapper is used for **Africa**, **BreizhCrop**, **Swiss Yield Mapping**, and **PEP725 Phenology** when you want calendar‑aligned views. For **CYBench**, use the in‑dataset `preprocess_raw_data()` method instead (it implements crop‑season specific logic).

### 2.3 Convention: time last + dates in `extras`

All time‑series datasets that participate in temporal aggregation follow the same convention:

- `x` or `x_dict[key]` has **time as the last axis**: `(F, T)` or `(C, T)` or `(C, H, W, T)`.
- `extras["dates"]` contains the corresponding dates as integers `YYYYMMDD`, either as:
  - a single 1D array, or
  - a dict of 1D arrays keyed by modality.

This is what allows generic wrappers to work without knowing dataset internals.

---

## 3. Normalization

Normalization is handled via statistics computed once on the train split and stored in JSON.

- **`compute_dataset_stats(dataset, path, ...)`** (in `cropbench.transforms.normalization.stats`):
  - Iterates over `(x, y, extras)` on a **train** dataset.
  - Supports:
    - single tensor `x` of shape `(F, T)` or `(F,)`, or
    - dict `x_dict[key]` with tensors of shape `(F, T)` / `(F,)`.
  - Computes per‑feature **mean** and **std**:
    - Either a global `(F,)` for single tensors, or
    - One `(F,)` per key for dicts.
  - Saves a JSON file with `mean`, `std`, and bookkeeping info (`eps`, `feature_axis`, keys).

- **`NormalizedDataset(base_ds, stats_path)`** (in `cropbench.transforms.normalization.wrapper`):
  - Wraps any dataset whose `__getitem__` returns `(x, y, extras)`.
  - On each `__getitem__`, it:
    - Loads stats from the JSON,
    - Applies `(x - mean) / (std + eps)` along the feature axis,
    - Returns `(x_norm, y, extras)`.

In `train_naive.py`, the preprocessing pipeline roughly does:

1. Instantiate the base dataset for each split.
2. Optionally wrap with:
   - `SpatialFlatteningDataset` (for Africa),
   - `TemporalAggregationDataset` (for calendar aggregation).
3. If `cfg.preprocessing.normalize.use_normalize` is `true`:
   - If `normalize_stats_path` is not set, derive a default path from the dataset root.
   - Call `compute_dataset_stats` on the train split (optionally controlled by `force_recompute`).
   - Wrap all splits in `NormalizedDataset` with the same stats file.

This ensures consistent normalization across train/val/test for tabular/flattened baselines.

---

## 4. Model types and how data is adapted

`train_naive.py` uses `cfg.model_type` to decide how to turn `(x, y, extras)` into inputs for a given baseline:

- **`model_type: "matrix"`** (RF / XGBoost / other tabular models)
  - Uses `dataset_to_matrix(ds)` from `cropbench.transforms.views.matrix`.
  - For each `(x, y, extras)`:
    - If `x` is a tensor `(F, T)` or array, it is flattened to a 1D vector.
    - If `x` is a dict, each value is flattened and concatenated in a deterministic key order.
  - Stacks these vectors into `X ∈ ℝ^{N×D}` and returns `(X, y, extras_list)`.

- **`model_type: "sequence"`** (e.g. GDD baseline)
  - Uses `collect_sequences(ds)`:
    - Assumes `x` is `(F, T)`; transposes to `(T, F)` for sequence‑first models.
    - Returns a Python list of `(T, F)` arrays plus a 1D label array.
  - `PhenologyGDDBaseline` then picks the appropriate temperature feature from `F`.

- **`model_type: "year_trend"`** (linear trend baseline)
  - Uses `collect_years_and_targets(ds, year_key)`:
    - Extracts `extras[year_key]` (e.g. `year` for CYBench, `harvest_year` for yieldmapping),
    - Builds 1D arrays for `years` and `targets`.
  - `YieldLinearTrendBaseline` fits a simple `y ≈ a + b * year` regression on these arrays.

All of these paths reuse the same dataset objects; only the **view** of the data changes.

---

## 5. Per‑dataset notes (high level)

For full details, see `cropbench/datasets/README.md`. Briefly:

- **CY-Bench Yield Forecasting Dataset**
  - Source: `external_code/AgML-CY-Bench`.
  - `CYBenchYieldDataset` reads CSV files (`yield`, `soil`, `location`, `meteo`, `fpar`, `ndvi`, `soil_moisture`) per crop/country.
  - Uses crop‑season calendars to define `sos_date`, `eos_date`, `cutoff_date`, and `season_window_length`.
  - `preprocess_raw_data(aggregate_time_series_to=...)`:
    - Interpolates daily series to a fixed crop‑season window (same length across years),
    - Optionally aggregates to `"week"` or `"dekad"`,
    - Replaces raw temporal sources with a single combined time‑series key.
  - Returns `(x_dict, y, extras)` with scalar static features and 1D temporal series (time last).

- **Swiss Yield Mapping Dataset**
  - Wrapper around NPZ + CSV produced by `preprocess_yieldmapping_switzerland.py`.
  - One sample per **pixel‑year**; `x` is `(F, T_i)` with variable length across pixels, `extras["dates"]` holds `YYYYMMDD` dates.
  - Suitable for matrix baselines via flattening and for sequence models via custom sequence adapters.

- **PEP725 Phenology Time Series**
  - Wrapper around NPZ + CSV produced by `preprocess_pep725_maize_to_phenology.py`.
  - Sequences are truncated to a common length `T = min(lengths)`, daily resolution; `extras["dates"]` holds `YYYYMMDD`.
  - Used with the GDD baseline (`PhenologyGDDBaseline`) and matrix baselines.

- **BreizhCrop**
  - Delegates to `breizhcrops.BreizhCrops` and concatenates regions into train/val/test.
  - Returns `(x, y, extras)` where `x` has shape `(num_features, sequence_length)`; `extras["dates"]` are DOA dates in `YYYYMMDD`.
  - Can be fed into `TemporalAggregationDataset` and matrix baselines.

- **Africa Crop Type Mapping**
  - Patch‑based segmentation dataset with multi‑modal time‑series imagery.
  - Use `SpatialFlatteningDataset` for pixel‑level samples and `TemporalAggregationDataset` for calendar buckets if desired.

---

## 6. Where to look next

- **Datasets**: `cropbench/datasets/README.md`
- **Preprocessing scripts**: `cropbench/utils/`
- **Naive baselines and training logic**: `train_naive.py`
- **Models**: `cropbench/models/` (RF, XGBoost, GDD, trend, LSTM, Transformer)

The intent is to keep `README.md` as a high‑level orientation, with `cropbench/datasets/README.md` and the configs under `configs/` as the main references for day‑to‑day use.
