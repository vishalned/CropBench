# CropBench

CropBench -- in development

---

## TODO / Future Work

- **Dataset normalization**
  - Add consistent feature normalization (e.g. mean/std per feature) for:
    - `BreizhCropDataset` (currently only scales reflectances: `x = x[:, selected_band_idxs] * 1e-4`)
    - `CYBenchYieldDataset` (currently exposes raw static + temporal features. The code also preprocesses the data by aggregating and trimming)
    - `PhenologyTimeSeriesDataset` (currently exposes raw `(T, F)` series from `.npz`)
    - `YieldMappingDatasetz` (currently exposes raw time series from .npz, need to normalize while also considering the trailing padded 0s.)
  - Keep `AfricaCropTypeMappingDataset` as-is (already supports per-country normalization via `normalize=True/False`).
- **Shared normalization utility**
  - Introduce a small, reusable normalization wrapper (e.g. a transform or helper class) that:
    - Computes feature statistics on the training split.
    - Applies normalization consistently across all time-series datasets.
