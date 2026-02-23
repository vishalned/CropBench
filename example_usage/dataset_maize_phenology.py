"""
Example usage of generic phenology time-series dataset (maize, PEP725 + OpenMeteo).

This script assumes you have already run:

    python -m cropbench.utils.preprocess_pep725_maize_to_phenology \\
        --pep725_dir PhenologyProject/phenology/data/pep725/data/MAI/PEP725_DE_440_000 \\
        --openmeteo_dir PhenologyProject/phenology/data/openmeteo/data \\
        --out_npz data/maize_de_meteo.npz \\
        --out_csv data/maize_de_phenology.csv

which creates:
    - data/maize_de_meteo.npz      # X: (N, T, 2) with daily temperature + daylight
    - data/maize_de_phenology.csv  # labels/metadata including target_doy (BBCH 51)
"""

import torch
from torch.utils.data import DataLoader

from cropbench.datasets import PhenologyTimeSeriesDataset
from cropbench.datasets.processing import TemporalAggregationDataset


def main():
    print("Loading maize phenology dataset (PEP725 maize_DE + OpenMeteo)...")
    dataset = PhenologyTimeSeriesDataset(
        meteo_npz_path="/gpfs/work4/0/prjs1788/CropBench/data/phenology/maize_de_meteo.npz",
        phenology_csv_path="/gpfs/work4/0/prjs1788/CropBench/data/phenology/maize_de_phenology.csv",
        target_column="target_doy",
        # aggregate=None,         # default: keep daily resolution
        # aggregate="week",       # optional: aggregate to weekly means
    )

    val_dataset = PhenologyTimeSeriesDataset(
        meteo_npz_path="/gpfs/work4/0/prjs1788/CropBench/data/phenology/maize_de_meteo.npz",
        phenology_csv_path="/gpfs/work4/0/prjs1788/CropBench/data/phenology/maize_de_phenology.csv",
        target_column="target_doy",
        split="val",
    )
    test_dataset = PhenologyTimeSeriesDataset(
        meteo_npz_path="/gpfs/work4/0/prjs1788/CropBench/data/phenology/maize_de_meteo.npz",
        phenology_csv_path="/gpfs/work4/0/prjs1788/CropBench/data/phenology/maize_de_phenology.csv",
        target_column="target_doy",
        split="test",
    )

    print(f"Train size: {len(dataset)}")
    print(f"Val size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")

    
    weekly = TemporalAggregationDataset(dataset, freq='weekly')

    print(f"Dataset size (N): {len(dataset)}")
    print(f"Sequence length (T): {dataset.sequence_length}")
    print(f"Number of features (F): {dataset.num_features}")
    print(f"num_classes (regression convention): {dataset.num_classes}")

    print(f"Weekly size: {len(weekly)}")
    print(f"Weekly sequence length: {weekly.sequence_length}")
    print(f"Weekly number of features: {weekly.num_features}")
    print(f"Weekly number of classes: {weekly.num_classes}")

    # sample
    print(f"Shape of a sample before temporal aggregation: {dataset[0][0].shape}")
    print(f"Shape of a sample after temporal aggregation: {weekly[0][0].shape}")
    exit()

    # Inspect a single sample
    print("\nSingle sample:")
    x, y, extras = dataset[0]
    print(f"  Time series shape x: {x.shape}  # (T, F)")
    print(f"  Target y (DOY of BBCH 51): {y.item()}")
    print(f"  Extras keys: {list(extras.keys())}")
    for key in ["field_id", "year", "lat", "lon", "crop_name", "bbch_code"]:
        if key in extras:
            print(f"    {key}: {extras[key]}")

    # Custom collate function for (x, y, extras)
    def collate_fn(batch):
        """Batch time-series phenology samples."""
        xs = torch.stack([item[0] for item in batch])  # (B, T, F)
        ys = torch.stack([item[1] for item in batch])  # (B,)
        extras_list = [item[2] for item in batch]      # list of dicts
        return xs, ys, extras_list

    # Create a DataLoader
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    print("\nIterating over a few batches...")
    for batch_idx, (xs, ys, extras_list) in enumerate(loader):
        print(f"Batch {batch_idx}:")
        print(f"  xs shape: {xs.shape}   # (batch_size, T, F)")
        print(f"  ys shape: {ys.shape}   # (batch_size,)")
        print(f"  First 5 targets: {ys.tolist()[:5]}")
        print(
            "  First 5 (field_id, year):",
            [(e.get("field_id"), e.get("year")) for e in extras_list[:5]],
        )
        if batch_idx >= 2:
            break


if __name__ == "__main__":
    main()

