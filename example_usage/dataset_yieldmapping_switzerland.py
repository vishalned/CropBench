"""
Example usage of the Swiss yield mapping time-series dataset
(Perich et al., cereals / winter wheat).

This script assumes you have already run:

    python -m cropbench.utils.preprocess_yieldmapping_switzerland \\
        --input-dir external_code/Data_Code_Yieldmapping_MS/cloud_free/yearly_train_test_sets/combined \\
        --crop ww \\
        --output-npz data/yieldmapping_ww_timeseries.npz \\
        --output-csv data/yieldmapping_ww_targets.csv

which creates:

    - data/yieldmapping_ww_timeseries.npz   # X: (N, T, F) padded sequences
    - data/yieldmapping_ww_targets.csv      # yield + metadata per pixel-year
"""

import torch
from torch.utils.data import DataLoader

from cropbench.datasets import YieldMappingSwitzerlandDataset
from cropbench.transforms import TemporalAggregationDataset
from cropbench.transforms import (
    compute_dataset_stats,
    NormalizedDataset,
    load_dataset_stats,
)


def main():
    print("Loading Swiss yield mapping dataset (winter wheat)...")
    dataset = YieldMappingSwitzerlandDataset(
        root_dir="/gpfs/work4/0/prjs1788/CropBench/data/yieldmapping",
        crop_name="cereals",
        split="train",
    )

    print(f"Dataset size: {len(dataset)}")
    print(f"Sequence length: {dataset.sequence_length}")
    print(f"Number of features: {dataset.num_features}")
    print(f"Number of classes: {dataset.num_classes}")
    print(f"Crop name: {dataset.crop_name}")

    x, y, extras = dataset[0]
    for key, value in x.items():
        print(f"  {key}: {value.shape}")
    print(f"Shape of y: {y.shape}")
    print(f"Extras: {extras.keys()}")
    print(f"feature names: {extras.get('feature_names')}")
    # exit()

    val_dataset = YieldMappingSwitzerlandDataset(
        root_dir="/gpfs/work4/0/prjs1788/CropBench/data/yieldmapping",
        crop_name="cereals",
        split="val",
    )
    test_dataset = YieldMappingSwitzerlandDataset(
        root_dir="/gpfs/work4/0/prjs1788/CropBench/data/yieldmapping",
        crop_name="cereals",
        split="test",
    )

    print(f"Val dataset size: {len(val_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    exit()

    weekly = TemporalAggregationDataset(dataset, freq="weekly")
    compute_dataset_stats(weekly, "data/train_normalizer_stats.json")
    normalized = NormalizedDataset(weekly, "data/train_normalizer_stats.json")

    stats = load_dataset_stats("data/train_normalizer_stats.json")
    print(stats)

    print(f"Weekly size: {len(weekly)}")
    print(f"Weekly sequence length: {weekly.sequence_length}")
    print(f"Weekly number of features: {weekly.num_features}")
    print(f"Weekly number of classes: {weekly.num_classes}")

    ## looping and printing a few samples before and after temporal aggregation
    for i in range(50):
        print(f"{dataset[i][0].shape} -> {weekly[i][0].shape}")

    exit()
    print(f"Dataset size (N): {len(dataset)}")
    print(f"Sequence length (T, padded): {dataset.sequence_length}")
    print(f"Number of features (F): {dataset.num_features}")
    print(f"num_classes (regression convention): {dataset.num_classes}")

    # Inspect a single sample
    print("\nSingle sample:")
    x, y, extras = dataset[0]
    print(f"  Time series shape x: {x.shape}  # (T, F)")
    print(f"  Target y (pixel yield): {y.item():.3f}")
    print(f"  Extras keys: {list(extras.keys())}")
    for key in ["coord_id", "FID", "harvest_year", "crop", "seq_length"]:
        if key in extras:
            print(f"    {key}: {extras[key]}")

    # If feature names are stored in the NPZ (as a 1D array), print them
    feature_names = extras.get("feature_names")
    if feature_names is not None:
        print("\n  Feature names (in channel order):")
        print(f"    {list(feature_names)}")

    # Custom collate function for (x, y, extras)
    def collate_fn(batch):
        """Batch pixel-level yield mapping samples."""
        xs = torch.stack([item[0] for item in batch])  # (B, T, F)
        ys = torch.stack([item[1] for item in batch])  # (B,)
        extras_list = [item[2] for item in batch]  # list of dicts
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
        if "seq_length" in extras_list[0]:
            seqs = [e["seq_length"] for e in extras_list[:5]]
            print(f"  First 5 seq_length values: {seqs}")
        if batch_idx >= 2:
            break


if __name__ == "__main__":
    main()
