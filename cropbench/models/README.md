# CropBench Models & Baselines

This directory contains the baseline models and Foundation Model adapters integrated into CropBench. The models range from classical tabular/tree-based algorithms and domain-specific heuristics to deep sequence models and pre-trained Earth Observation (EO) Foundation Models.

---

## Table of Contents

- [1. Model Taxonomy & Summary](#1-model-taxonomy--summary)
- [2. Classical & Tabular Baselines](#2-classical--tabular-baselines)
  - [RandomForestBaseline](#randomforestbaseline)
  - [XGBoostBaseline](#xgboostbaseline)
  - [TabPFNBaseline](#tabpfnbaseline)
- [3. Domain & Trend Baselines](#3-domain--trend-baselines)
  - [PhenologyGDDBaseline](#phenologygddbaseline)
  - [PhenologyMeanBaseline](#phenologymeanbaseline)
  - [YieldLinearTrendBaseline](#yieldlineartrendbaseline)
- [4. Deep Learning Sequence Models](#4-deep-learning-sequence-models)
  - [LSTMBaseline](#lstmbaseline)
  - [TransformerBaseline](#transformerbaseline)
- [5. Earth Observation Foundation Models](#5-earth-observation-foundation-models)
  - [CropFMBackbonePooled](#cropfmbackbonepooled)
  - [GalileoBackbone](#galileobackbone)
- [6. Data Views & Integration](#6-data-views--integration)
- [7. Code Examples](#7-code-examples)

---

## 1. Model Taxonomy & Summary

CropBench categorizes models by their input representation and architectural family:

| Model Name | Category | Primary Task Type | Input Representation | Config Path |
| :--- | :--- | :--- | :--- | :--- |
| **RandomForestBaseline** | Classical / Tabular | Regression & Classification | Matrix $X \in \mathbb{R}^{N \times D}$ | `configs/model/rf.yaml` |
| **XGBoostBaseline** | Classical / Tabular | Regression & Classification | Matrix $X \in \mathbb{R}^{N \times D}$ | `configs/model/xgboost.yaml` |
| **TabPFNBaseline** | Classical / Tabular | Regression & Classification | Matrix $X \in \mathbb{R}^{N \times D}$ | `configs/model/tabpfn.yaml` |
| **PhenologyGDDBaseline** | Domain Heuristic | Phenology DOY Regression | Daily sequence $(B, T, F)$ | `configs/model/gdd.yaml` |
| **PhenologyMeanBaseline** | Domain Baseline | Phenology DOY Regression | Target scalar $y \in \mathbb{R}$ | `configs/model/phenology_mean.yaml` |
| **YieldLinearTrendBaseline** | Trend Baseline | Yield Forecasting | Year scalar per location | `configs/model/yield_trend.yaml` |
| **LSTMBaseline** | Deep Sequence | Time-Series Forecasting | Tensor $(B, T, F)$ or $(B, F, T)$ | `configs/model/lstm.yaml` |
| **TransformerBaseline** | Deep Sequence | Time-Series Forecasting | Tensor $(B, T, F)$ or $(B, F, T)$ | `configs/model/transformer.yaml` |
| **CropFMBackbonePooled** | EO Foundation Model | Multi-modal EO Tasks | Multi-spectral S2 series | `configs/model/cropfm.yaml` |
| **GalileoBackbone** | EO Foundation Model | Multi-modal EO Tasks | Multi-band EO cubes | `configs/model/galileo.yaml` |

---

## 2. Classical & Tabular Baselines

Classical models ingest tabular representations produced by flattening time series or concatenating static and temporal features.

### RandomForestBaseline
- **Module**: `cropbench.models.random_forest`
- **Class**: `RandomForestBaseline(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1, mode="regression", **kwargs)`
- **Description**: Wraps Scikit-Learn's `RandomForestRegressor` and `RandomForestClassifier`. Fits directly on 2D matrix arrays $X \in \mathbb{R}^{N \times D}$.
- **Usage**:
  ```python
  from cropbench.models import RandomForestBaseline
  model = RandomForestBaseline(n_estimators=200, mode="regression")
  model.fit(X_train, y_train)
  preds = model.predict(X_test)
  ```

### XGBoostBaseline
- **Module**: `cropbench.models.xgboost`
- **Class**: `XGBoostBaseline(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, mode="regression", **kwargs)`
- **Description**: Wraps `xgboost.XGBRegressor` and `xgboost.XGBClassifier`. Provides gradient boosted decision trees for high-dimensional flattened satellite/meteo vectors.
- **Usage**:
  ```python
  from cropbench.models import XGBoostBaseline
  model = XGBoostBaseline(n_estimators=300, learning_rate=0.05)
  model.fit(X_train, y_train)
  ```

### TabPFNBaseline
- **Module**: `cropbench.models.tabpfn`
- **Class**: `TabPFNBaseline(mode="regression", **kwargs)`
- **Description**: Prior-Data Fitted Network for tabular data, enabling zero-shot or fast tabular inference on small-to-medium datasets.

---

## 3. Domain & Trend Baselines

Domain-specific baselines model agronomical principles directly (such as accumulated heat units or historical multi-year trends).

### PhenologyGDDBaseline
- **Module**: `cropbench.models.phenology_gdd`
- **Class**: `PhenologyGDDBaseline(base_temp=10.0, target_gdd=500.0, temp_min_key="tmin", temp_max_key="tmax", temp_avg_key="tavg")`
- **Description**: Calculates Growing Degree Days (GDD) accumulated over the growing season:
  $$\text{GDD}_t = \max\left(0, \frac{T_{\text{max}} + T_{\text{min}}}{2} - T_{\text{base}}\right)$$
  Predicts the event Day-of-Year (DOY) when total cumulative GDD reaches a target threshold.
- **Usage**:
  ```python
  from cropbench.models import PhenologyGDDBaseline
  gdd_model = PhenologyGDDBaseline(base_temp=10.0, target_gdd=450.0)
  # Fits optimal target_gdd on training set if fit() is called
  gdd_model.fit(sequences, targets)
  preds = gdd_model.predict(sequences)
  ```

### PhenologyMeanBaseline
- **Module**: `cropbench.models.phenology_mean`
- **Class**: `PhenologyMeanBaseline()`
- **Description**: Predicts the historical mean DOY target across all training observations. Serves as a naive baseline for time-to-event regression.

### YieldLinearTrendBaseline
- **Module**: `cropbench.models.yield_trend`
- **Class**: `YieldLinearTrendBaseline()`
- **Description**: Fits a linear trend model $y \approx a + b \cdot \text{year}$ per location or across the dataset to model yield gain from technological progress over time.

---

## 4. Deep Learning Sequence Models

PyTorch sequence models process raw time-series tensors directly without spatial or temporal flattening.

### LSTMBaseline
- **Module**: `cropbench.models.lstm`
- **Class**: `LSTMBaseline(input_dim, hidden_dim=64, num_layers=2, output_dim=1, dropout=0.1, bidirectional=False)`
- **Description**: Standard recurrent neural network with LSTM cells for processing temporal sequences $(B, T, F)$ for regression or classification.
- **Usage**:
  ```python
  from cropbench.models import LSTMBaseline
  import torch

  model = LSTMBaseline(input_dim=13, hidden_dim=128, output_dim=1)
  x = torch.randn(32, 45, 13) # (batch_size, seq_len, num_features)
  out = model(x)
  ```

### TransformerBaseline
- **Module**: `cropbench.models.transformer`
- **Class**: `TransformerBaseline(input_dim, d_model=64, nhead=4, num_layers=2, output_dim=1, dropout=0.1)`
- **Description**: Multi-head self-attention Transformer Encoder for time series with positional encodings.

---

## 5. Earth Observation Foundation Models

CropBench integrates state-of-the-art pre-trained Earth Observation Foundation Models for zero-shot evaluation and fine-tuning.

### CropFMBackbonePooled
- **Module**: `cropbench.models.cropfm`
- **Class**: `CropFMBackbonePooled(...)`
- **Description**: Fine-tuning wrapper around the CropFM foundation model backbone, performing global pooling over spatial and temporal dimensions.

### GalileoBackbone
- **Module**: `cropbench.models.galileo`
- **Class**: `GalileoBackbone(...)`
- **Description**: Adapter for the Galileo multi-spectral foundation model architecture.

---

## 6. Data Views & Integration

In CropBench, `train.py` uses the `model_type` field in experiment YAML configs to adapt dataset outputs `(x, y, extras)` into model inputs:

1. **`model_type: "matrix"`**:
   Uses `cropbench.transforms.views.matrix.dataset_to_matrix(dataset)` to flatten tensors to 1D vectors and stack them into a 2D matrix $X \in \mathbb{R}^{N \times D}$. Used by `RandomForestBaseline`, `XGBoostBaseline`, and `TabPFNBaseline`.

2. **`model_type: "sequence"`**:
   Uses `collect_sequences(dataset)` to extract 2D temporal arrays $(T, F)$ per sample. Used by `LSTMBaseline`, `TransformerBaseline`, and `PhenologyGDDBaseline`.

3. **`model_type: "year_trend"`**:
   Extracts `year` from `extras` and pairs it with target $y$ for fitting `YieldLinearTrendBaseline`.

---

## 7. Code Examples

### Initializing and Running an XGBoost Experiment

```python
from cropbench.datasets import CYBenchYieldDataset
from cropbench.transforms.views.matrix import dataset_to_matrix
from cropbench.models import XGBoostBaseline

# 1. Instantiate dataset
ds_train = CYBenchYieldDataset("maize_DE", root_dir="./data/cybench", split="train")
ds_test = CYBenchYieldDataset("maize_DE", root_dir="./data/cybench", split="test")

# 2. Extract matrix view X, y
X_train, y_train, _ = dataset_to_matrix(ds_train)
X_test, y_test, _ = dataset_to_matrix(ds_test)

# 3. Fit baseline
model = XGBoostBaseline(n_estimators=100, max_depth=5)
model.fit(X_train, y_train)

# 4. Predict
preds = model.predict(X_test)
```
