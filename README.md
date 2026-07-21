# CropBench: A set of heterogeneous agriculture tasks to evaluate models

**CropBench** is a standardized benchmarking suite designed for multi-modal, spatial-temporal machine learning in agriculture. It unifies diverse agricultural evaluation tasks—ranging from crop yield forecasting and pixel-level yield mapping to crop type classification, semantic segmentation, and time-to-event phenology prediction—under a single, clean PyTorch interface.

---

## Table of Contents

- [1. Overview & Key Features](#1-overview--key-features)
- [2. Quickstart & Installation](#2-quickstart--installation)
- [3. Documentation Hub](#3-documentation-hub)
- [4. Benchmark Datasets](#4-benchmark-datasets)
- [5. Baseline & Foundation Models](#5-baseline--foundation-models)
- [6. Generic Preprocessing & Data Wrappers](#6-generic-preprocessing--data-wrappers)
  - [6.1 Spatial Flattening](#61-spatial-flattening)
  - [6.2 Temporal Calendar Alignment](#62-temporal-calendar-alignment)
  - [6.3 Standardized Normalization](#63-standardized-normalization)
- [7. Benchmark Training & Evaluation Workflow](#7-benchmark-training--evaluation-workflow)
- [8. Repository Structure](#8-repository-structure)
- [9. Citation](#9-citation)

---

## 1. Overview & Key Features

Agricultural tasks present unique ML challenges: irregular temporal sampling, complex multi-modal satellite sensors (Sentinel-1 SAR, Sentinel-2 Optical, Planet, weather reanalysis), spatial shifts, and varying spatial resolutions (patch-level, parcel-level, pixel-level, NUTS-3 regional).

CropBench addresses these challenges with:
- **Standardized Tuple API**: Every dataset implements a uniform `(x, y, extras)` item contract.
- **Heterogeneous Task Coverage**: Yield forecasting, pixel yield mapping, crop type classification, semantic segmentation, and phenology prediction.
- **Generic Data Wrappers**: Modular components for spatial patch flattening, calendar-aligned temporal aggregation, and per-split feature normalization.
- **Unified Training Pipeline**: A Hydra-backed entrypoint (`train.py`) supporting classical tabular baselines, deep sequence architectures, and Earth Observation (EO) Foundation Models (CropFM, Galileo).

---

## 2. Quickstart & Installation

### Setup Environment

```bash
# Clone repository
git clone https://github.com/vishalned/CropBench.git
cd CropBench

# Create and activate environment
conda create -n cropbench python=3.11 -y
conda activate cropbench

# Install in editable mode
pip install -e .
```

### Run an Experiment

Run baseline training via Hydra configuration entrypoint:

```bash
# Train Random Forest baseline on Swiss Yield Mapping
python train.py experiment=yieldmapping_switzerland/rf

# Train XGBoost on CY-Bench Maize Germany
python train.py experiment=cybench_maize_de/xgboost

# Run LSTM sequence baseline
python train.py experiment=cybench_maize_de/lstm
```

---

## 3. Documentation Hub

For in-depth guides and API references, explore our specialized documentation modules:

- 📊 **[Datasets Guide](cropbench/datasets/README.md)**: Deep dive into dataset formats, satellite modalities, raw directory layouts, crop calendars, and output tuple specs.
- 🤖 **[Models & Baselines Guide](cropbench/models/README.md)**: Details on classical models, deep learning sequence models, domain heuristics, and pre-trained EO Foundation Models.

---

## 4. Benchmark Datasets

CropBench integrates 6 curated dataset suites covering diverse geographic regions and agricultural tasks:

| Dataset | Task Type | Modalities | Resolution / Axis | Target | Link |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CY-Bench** | Crop Yield Forecasting | Meteo, FPAR, NDVI, SSM, Soil | Region (NUTS-3), Daily/Dekadal | Yield (t/ha) | [Details](cropbench/datasets/README.md#2-cy-bench-yield-forecasting-dataset) |
| **Swiss Yield Mapping** | Pixel Yield Mapping | Sentinel-2 L2A (10 bands), Meteo | Pixel-level (10m), ~8–11 scenes | Pixel Yield | [Details](cropbench/datasets/README.md#3-swiss-yield-mapping-dataset-perich-et-al) |
| **BreizhCrop** | Crop Type Classification | Sentinel-2 L2A (13 bands) | Parcel-level, 45 time steps | 13 Crop Types | [Details](cropbench/datasets/README.md#4-breizhcrop-crop-type-classification-dataset) |
| **Maize Phenology** | Time-to-Event Regression | OpenMeteo (Mean Temp, Daylight) | Station-level, 365 daily steps | BBCH 51 DOY | [Details](cropbench/datasets/README.md#5-pep725--openmeteo-maize-phenology-dataset) |
| **YieldSAT** | Crop Yield Prediction | Sentinel-2, Weather, DEM, Soil | Farm/Pixel-level, 24 time steps | Crop Yield | [Details](cropbench/datasets/README.md#6-yieldsat-crop-yield-dataset) |
| **CropHarvest** | Crop Classification | Sentinel-1, Sentinel-2, Meteo, DEM | Global points, 12 monthly steps | Crop Label | [Details](cropbench/datasets/README.md#7-cropharvest-land-cover--crop-dataset) |

---

## 5. Baseline & Foundation Models

CropBench supports four model families wired into a standardized evaluation pipeline:

1. **Classical / Tabular Baselines**: `RandomForestBaseline`, `XGBoostBaseline`, `TabPFNBaseline`.
2. **Domain & Trend Baselines**: `PhenologyGDDBaseline` (Growing Degree Days), `PhenologyMeanBaseline`, `YieldLinearTrendBaseline`.
3. **Deep Learning Sequence Models**: `LSTMBaseline`, `TransformerBaseline`.
4. **Earth Observation Foundation Models**: `CropFMBackbonePooled` (CropFM), `GalileoBackbone` (Galileo).

See the **[Models README](cropbench/models/README.md)** for architecture details and parameter specifications.

---

## 6. Generic Preprocessing & Data Wrappers

### 6.1 Spatial Flattening
Module: `cropbench.datasets.processing.spatial`
- **`SpatialFlatteningDataset`**: Converts multi-modal patch tensors $(C, H, W, T)$ into pixel-level sample representations $(C, T)$ for tabular baselines.

### 6.2 Temporal Calendar Alignment
Module: `cropbench.datasets.processing.temporal`
- **`TemporalAggregationDataset`**: Aggregates time-last tensors $(F, T)$ into uniform calendar buckets (`'weekly'`, `'biweekly'`, `'monthly'`, `'dekad'`) using reduction strategies (`'mean'`, `'max'`, `'median'`).

### 6.3 Standardized Normalization
Module: `cropbench.transforms.normalization`
- **`compute_dataset_stats`**: Computes mean and standard deviation per feature across the training split and writes them to a JSON file.
- **`NormalizedDataset`**: Wraps any dataset to apply $x_{\text{norm}} = \frac{x - \mu}{\sigma + \epsilon}$ dynamically on `__getitem__`.

---

## 7. Benchmark Training & Evaluation Workflow

All experiments are controlled via Hydra configuration files in `configs/`.

```
configs/
├── config.yaml              # Global default settings
├── dataset/                 # Dataset configurations (cybench.yaml, yieldmapping.yaml, etc.)
├── model/                   # Model hyperparameters (rf.yaml, xgboost.yaml, cropfm.yaml, etc.)
├── experiment/              # Combined experiment configs (dataset + model + wrappers)
└── trainer/                 # Training strategies (naive, lightning_nn, lightning_fm, walk_forward)
```

The unified entrypoint `train.py` maps `trainer.type` to the corresponding trainer module:

```python
# train.py dispatch mapping
model_mapping = {
    "naive": train_naive,         # Classical models & GDD
    "lightning_nn": train_nn,     # Deep PyTorch sequence models
    "lightning_fm": train_fm,     # EO Foundation model fine-tuning
    "walk_forward": train_walk_forward, # Temporal cross-validation
}
```

---

## 8. Repository Structure

```
CropBench/
├── README.md                      # Main repository documentation & TOC
├── train.py                       # Main Hydra entrypoint for all benchmark experiments
├── pyproject.toml                 # Package configuration
├── requirements.txt               # Dependencies
├── configs/                       # Hydra configuration directory
│   ├── config.yaml
│   ├── dataset/                   # Per-dataset configs
│   ├── model/                     # Per-model configs
│   └── experiment/                # Experiment definitions
├── cropbench/                     # Core Python package
│   ├── datasets/                  # Dataset implementations & dataset README
│   │   ├── README.md
│   │   ├── cybench.py
│   │   ├── yieldmapping.py
│   │   ├── breizhcrop.py
│   │   ├── phenology.py
│   │   ├── yieldsat.py
│   │   └── cropharvest.py
│   ├── models/                    # Model wrappers & models README
│   │   ├── README.md
│   │   ├── random_forest.py
│   │   ├── xgboost.py
│   │   ├── lstm.py
│   │   ├── transformer.py
│   │   └── cropfm.py
│   ├── training/                  # Training loops (naive, nn, fm, walk-forward)
│   ├── transforms/                # Data views & normalization wrappers
│   └── utils/                     # Preprocessing scripts
```

---

## 9. Citation

If you use CropBench in your research or evaluation benchmark, please cite our repository:

```bibtex
@software{cropbench2026,
  author       = {Nedungadi, Vishal and Contributors},
  title        = {CropBench: A set of heterogeneous agriculture tasks to evaluate models},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub Repository},
  howpublished = {\url{https://github.com/vishalned/CropBench}}
}
```
