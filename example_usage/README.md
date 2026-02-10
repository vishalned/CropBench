# Example Usage

This directory contains example scripts for each dataset in CropBench.

## Files

- `dataset_breizhcrop.py` - Example usage of BreizhCrop dataset (crop classification)
- `dataset_africa_crop_type_mapping.py` - Example usage of Africa Crop Type Mapping dataset (semantic segmentation)
- `dataset_cybench.py` - Example usage of CY-Bench dataset (crop yield forecasting)
- `dataset_maize_phenology.py` - Example usage of PEP725 + OpenMeteo maize phenology dataset (time-to-event regression)

## Running Examples

```bash
# BreizhCrop
python example_usage/dataset_breizhcrop.py

# Africa Crop Type Mapping
python example_usage/dataset_africa_crop_type_mapping.py

# CY-Bench
python example_usage/dataset_cybench.py

# Maize phenology (PEP725 maize_DE + OpenMeteo)
python example_usage/dataset_maize_phenology.py
```

