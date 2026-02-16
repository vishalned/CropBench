# CropBench

CropBench -- in development

---

## Normalization (ML training ready)

- **AfricaCropTypeMappingDataset** is unchanged: it already supports per-country normalization via `normalize=True/False`.
- **Other time-series datasets** (BreizhCrop, PhenologyTimeSeries, YieldMapping, and temporal views of CYBench) can use the shared **transforms**:
  - **`TimeSeriesFeatureNormalizer`** in `cropbench.transforms`: computes per-feature mean/std on the training split (optionally using `seq_lengths` to ignore padded time steps). Use `fit()` on train data, then `transform()` on train/val/test.
  - **`fit_normalizer_from_dataset(dataset, ...)`**: convenience that iterates a dataset and fits the normalizer; supports `seq_length_key="seq_length"` for padded datasets like YieldMapping.
  - **`NormalizedDataset(dataset, normalizer)`**: wrapper that applies the normalizer in `__getitem__`. Fit the normalizer on the train split only, then wrap all splits with the same normalizer.

Example:

```python
from cropbench.transforms import TimeSeriesFeatureNormalizer, fit_normalizer_from_dataset, NormalizedDataset

train_ds = SomeTimeSeriesDataset(...)  # e.g. PhenologyTimeSeriesDataset, YieldMappingDataset
normalizer = fit_normalizer_from_dataset(train_ds, seq_length_key="seq_length")  # omit key if no padding
train_ds = NormalizedDataset(train_ds, normalizer)
val_ds = NormalizedDataset(val_ds, normalizer)
```

---

## Baseline models

Baseline models for time-series inputs of shape `(T, F)` (or batched `(B, T, F)`):

- **RandomForestBaseline** (`cropbench.models`): flattens `(T, F)` to `(T*F,)` and uses sklearn `RandomForestClassifier` or `RandomForestRegressor`. Use for classification (`num_classes > 1`) or regression (`num_classes == 1`). Requires `scikit-learn`.
- **LSTMBaseline** (`cropbench.models`): PyTorch LSTM; optional `lengths` for masking padding. Output `(B, num_classes)` or `(B,)` for regression.
- **TransformerBaseline** (`cropbench.models`): Naive transformer encoder (linear proj, sinusoidal positional encoding, encoder layers, mean pool, linear head). Optional `lengths` for key_padding_mask.

---

## TODO / Future Work

- **Dataset normalization**
  - **BreizhCropDataset**: use `NormalizedDataset` + `TimeSeriesFeatureNormalizer` on top of the existing wrapper (reflectance scaling remains in the underlying breizhcrops lib).
  - **CYBenchYieldDataset**: expose temporal slice as `(T, F)` and apply the same normalizer; static features can be normalized separately or passed through.
  - **PhenologyTimeSeriesDataset** / **YieldMappingDataset**: use `fit_normalizer_from_dataset(train_ds, seq_length_key="seq_length")` for YieldMapping and no `seq_length_key` for Phenology, then wrap with `NormalizedDataset`.
  - Keep `AfricaCropTypeMappingDataset` as-is (already supports per-country normalization via `normalize=True/False`).
