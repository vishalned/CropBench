"""
Example usage of Africa Crop Type Mapping dataset
"""

import torch
from torch.utils.data import DataLoader
from cropbench.datasets import AfricaCropTypeMappingDataset
from cropbench.transforms import SpatialFlatteningDataset, TemporalAggregationDataset


def main():
    # Initialize dataset
    print("Loading Africa Crop Type Mapping dataset...")
    dataset = AfricaCropTypeMappingDataset(
        root_dir='/gpfs/work4/0/prjs1788/CropBench/data/africa_crop_type_mapping_v1.0/',
        country='ghana',  # or 'southsudan'
        split='train',
        modalities=['sentinel2'],
        resize_planet=False,
        calculate_bands=False,
        normalize=True
    )

    val_dataset = AfricaCropTypeMappingDataset(
        root_dir='/gpfs/work4/0/prjs1788/CropBench/data/africa_crop_type_mapping_v1.0/',
        country='ghana',  # or 'southsudan'
        split='val',
        modalities=['sentinel2'],
        resize_planet=False,
        calculate_bands=False,
        normalize=True
    )

    test_dataset = AfricaCropTypeMappingDataset(
        root_dir='/gpfs/work4/0/prjs1788/CropBench/data/africa_crop_type_mapping_v1.0/',
        country='ghana',  # or 'southsudan'
        split='test',
        modalities=['sentinel2'],
        resize_planet=False,
        calculate_bands=False,
        normalize=True
    )

    print(f"Train dataset size: {len(dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    print(f"Sequence length: {dataset.sequence_length}")
    print(f"Number of features: {dataset.num_features}")
    print(f"Number of classes: {dataset.num_classes}")

    x, y, extras = dataset[0]
    print(f"x: {x.keys()}")
    for key, value in x.items():
        print(f"  {key}: {value.shape}")
    print(f"y: {y.shape}")
    print(f"y values: {y.unique()}")
    print(f"extras: {extras.keys()}")
    print(f"feature names: {extras.get('feature_names')}")
    print(f"feature groupings: {extras.get('feature_groupings')}")

    exit()

    print("--------------------------------")
    print("Flattening dataset...")
    print("--------------------------------")

    dataset_flattened = SpatialFlatteningDataset(dataset)

    print(f"Dataset flattened size: {len(dataset_flattened)}")
    print(f"Sequence length: {dataset_flattened.sequence_length}")
    print(f"Number of features: {dataset_flattened.num_features}")
    print(f"Number of classes: {dataset_flattened.num_classes}")

    x, y, extras = dataset_flattened[0]
    print(f"x: {x.keys()}")
    for key, value in x.items():
        print(f"  {key}: {value.shape}")
    # exit()

    print("--------------------------------")
    print("Aggregating dataset...")
    print("--------------------------------")
    dataset_aggregated = TemporalAggregationDataset(dataset_flattened)

    print(f"Dataset aggregated size: {len(dataset_flattened)}")
    print(f"Dataset aggregated size: {len(dataset_aggregated)}")
    print(f"Sequence length: {dataset_aggregated.sequence_length}")
    print(f"Number of features: {dataset_aggregated.num_features}")
    print(f"Number of classes: {dataset_aggregated.num_classes}")

    x, y, extras = dataset_aggregated[0]
    print(f"x: {x.keys()}")
    for key, value in x.items():
        print(f"  {key}: {value.shape}")
    exit()

    
    print(f"Dataset size: {len(dataset)}")
    print(f"Sequence length: {dataset.sequence_length}")
    print(f"Number of features: {dataset.num_features}")
    print(f"Number of classes: {dataset.num_classes}")
    print(f"Country: {dataset.country}")
    
    # Get a single sample
    print("\nSingle sample:")
    x, y, extras = dataset[0]
    print(f"Input x type: {type(x)}")
    print(f"Input x keys: {x.keys() if isinstance(x, dict) else 'N/A'}")
    if isinstance(x, dict):
        for key, value in x.items():
            print(f"  {key} shape: {value.shape}")
    print(f"Label y shape: {y.shape}")
    print(f"Extras: {extras}")
    
    # Custom collate function for spatial-temporal data
    def collate_fn(batch):
        """Custom collate function to handle (x, y, extras) tuples."""
        # x is a dict with 's1', 's2', 'planet' keys
        # y is a spatial label map
        # extras is a dict
        x_dicts = [item[0] for item in batch]
        y_tensors = torch.stack([item[1] for item in batch])
        extras_list = [item[2] for item in batch]
        
        # Stack each satellite data separately
        x_batched = {}
        for key in x_dicts[0].keys():
            x_batched[key] = torch.stack([x[key] for x in x_dicts])
        
        return x_batched, y_tensors, extras_list
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=4,  # Smaller batch size for spatial data
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Iterate over a few batches
    print("\nIterating over batches...")
    for batch_idx, (x_batched, y_batched, extras_list) in enumerate(dataloader):
        print(f"Batch {batch_idx}:")
        print(f"  x_batched keys: {x_batched.keys()}")
        for key, value in x_batched.items():
            print(f"  {key} shape: {value.shape}")
        print(f"  y_batched shape: {y_batched.shape}")
        print(f"  Extras (location_ids): {[e.get('location_id') for e in extras_list]}")
        
        if batch_idx >= 2:  # Only show first 3 batches
            break


if __name__ == "__main__":
    main()
