"""
Example usage of BreizhCrop dataset
"""

import torch
from torch.utils.data import DataLoader
from cropbench.datasets import BreizhCropDataset
from cropbench.transforms import TemporalAggregationDataset


def main():
    # Initialize datasets for each split (frh01+frh02=train, frh03=val, frh04=test)
    root = "/gpfs/work4/0/prjs1788/CropBench/data/breizhcrops_dataset/"
    print("Loading BreizhCrop datasets...")
    train_dataset = BreizhCropDataset(level='L2A', split='train', root_dir=root)
    val_dataset = BreizhCropDataset(level='L2A', split='val', root_dir=root)
    test_dataset = BreizhCropDataset(level='L2A', split='test', root_dir=root)

    
    # Use train split for reporting common properties
    print(f"Train size: {len(train_dataset)}")
    print(f"Val size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")
    print(f"Sequence length: {train_dataset.sequence_length}")
    print(f"Number of features: {train_dataset.num_features}")
    print(f"Number of classes: {train_dataset.num_classes}")


    x, y, extras = train_dataset[0]
    print(f"x: {x.keys()}")
    for key, value in x.items():
        print(f"  {key}: {value.shape}")
    print(f"y: {y.shape}")
    print(f"extras: {extras.keys()}")
    print(f"feature names: {extras.get('feature_names')}")
    print(f"feature groupings: {extras.get('feature_groupings')}")
    exit()


    weekly = TemporalAggregationDataset(train_dataset, freq='weekly')
    print(f"Weekly size: {len(weekly)}")
    print(f"Weekly sequence length: {weekly.sequence_length}")
    print(f"Weekly number of features: {weekly.num_features}")
    print(f"Weekly number of classes: {weekly.num_classes}")

    # print the shape of a sample before and after temporal aggregation
    print(f"Shape of a sample before temporal aggregation: {train_dataset[0][0].shape}")
    print(f"Shape of a sample after temporal aggregation: {weekly[0][0].shape}")
    exit()
    
    # Custom collate function
    def collate_fn(batch):
        """Custom collate function to handle (x, y, extras) tuples."""
        time_series = torch.stack([item[0] for item in batch])
        labels = torch.stack([item[1] for item in batch])
        extras = [item[2] for item in batch]  # List of dicts with metadata
        return time_series, labels, extras
    
    # Create dataloaders for each split
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Iterate over a few batches from train loader
    print("\nIterating over train batches...")
    for batch_idx, (time_series, labels, extras) in enumerate(train_loader):
        print(f"Batch {batch_idx}:")
        print(f"  Time series shape: {time_series.shape}")  # Should be (batch_size, 45, 10)
        print(f"  Labels shape: {labels.shape}")  # Should be (batch_size,)
        print(f"  Labels: {labels.tolist()[:5]}...")  # Show first 5
        print(f"  Extras (field_ids): {[e.get('field_id') for e in extras][:5]}...")  # Show first 5
        
        if batch_idx >= 2:  # Only show first 3 batches
            break
    
    # Get a single sample
    print("\nSingle sample:")
    x, y, extras = train_dataset[0]
    print(f"Time series shape: {x.shape}")
    print(f"Label: {y.item()}")
    print(f"Extras: {extras}")


if __name__ == "__main__":
    main()
