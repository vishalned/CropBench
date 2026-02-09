"""
Example usage of CY-Bench crop yield forecasting dataset
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from cropbench.datasets import CYBenchYieldDataset


def main():
    # Initialize dataset - single country
    print("Loading CY-Bench dataset (maize, Germany)...")
    dataset_de = CYBenchYieldDataset("maize_DE", root_dir='/gpfs/work4/0/prjs1788/CropBench/data/cybench/', split='train')
    
    print(f"Dataset size: {len(dataset_de)}")
    print(f"Sequence length: {dataset_de.sequence_length}")
    print(f"Number of features: {dataset_de.num_features}")
    print(f"Number of classes: {dataset_de.num_classes}")
    print(f"Crop: {dataset_de.crop}")
    print(f"Countries: {dataset_de.countries}")
    print(f"Feature names: {dataset_de.feature_names[:10]}...")  # Show first 10
    
    # Get a single sample (returns tuple: x_dict, y, extras)
    print("\nSingle sample (first sample):")
    x_dict, y, extras = dataset_de[0]
    print(f"Features dictionary keys: {list(x_dict.keys())}")
    
    # Separate static and temporal features
    static_features = []
    temporal_features = []
    for key, value in x_dict.items():
        if isinstance(value, torch.Tensor):
            if value.dim() == 1 and len(value) > 1:
                temporal_features.append(key)
            else:
                static_features.append(key)
        else:
            static_features.append(key)
    
    print(f"Static features: {static_features}")
    print(f"Temporal features: {temporal_features}")
    for key in list(x_dict.keys())[:5]:  # Show first 5 features
        value = x_dict[key]
        if isinstance(value, torch.Tensor):
            print(f"  {key}: shape {value.shape}, dtype {value.dtype}")
        else:
            print(f"  {key}: {value} (scalar)")
    print(f"Yield: {y.item()}")
    print(f"Location: {extras['location_id']}, Year: {extras['year']}")
    
    # Get different splits
    train_dataset = dataset_de.get_split('train')
    val_dataset = dataset_de.get_split('val')
    test_dataset = dataset_de.get_split('test')
    
    print(f"\nTrain size: {len(train_dataset)}")
    print(f"Val size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")
    
    # Custom collate function (following CY-Bench's TorchDataset.collate_fn approach)
    def batch_tensors(*ts):
        """Helper function to batch tensors (from CY-Bench)."""
        return torch.cat([t.unsqueeze(0) for t in ts], dim=0)
    
    def collate_fn(batch):
        """
        Custom collate function following CY-Bench's TorchDataset.collate_fn.
        
        Batches each feature separately:
        - Static features: stacked as (batch_size,) tensors
        - Temporal features: padded/truncated and stacked as (batch_size, max_seq_len) tensors
        """
        x_dicts, yields, extras_list = zip(*batch)
        
        # Collect all feature keys from all samples
        all_keys = set()
        for x_dict in x_dicts:
            all_keys.update(x_dict.keys())
        
        # Batch each feature separately (like CY-Bench's collate_fn)
        batched_features = {}
        for key in all_keys:
            # Collect all values for this feature
            feature_list = []
            max_len = 0
            is_temporal = False
            
            for x_dict in x_dicts:
                if key in x_dict:
                    tensor = x_dict[key]
                    feature_list.append(tensor)
                    # Check if temporal (1D array with len > 1)
                    if tensor.dim() == 1 and len(tensor) > 1:
                        is_temporal = True
                        if len(tensor) > max_len:
                            max_len = len(tensor)
                else:
                    # Missing feature - skip for now (shouldn't happen after alignment)
                    continue
            
            if not feature_list:
                continue
            
            # Batch the feature
            if is_temporal and max_len > 0:
                # Temporal feature: pad/truncate to max_len
                padded_features = []
                for feat in feature_list:
                    if len(feat) < max_len:
                        # Pad with last value
                        pad_size = max_len - len(feat)
                        if len(feat) > 0:
                            padding = feat[-1:].expand(pad_size)
                        else:
                            padding = torch.zeros(pad_size, dtype=torch.float32)
                        feat = torch.cat([feat, padding], dim=0)
                    elif len(feat) > max_len:
                        # Truncate
                        feat = feat[:max_len]
                    padded_features.append(feat)
                batched_features[key] = batch_tensors(*padded_features)  # (batch_size, max_len)
            else:
                # Static feature: batch scalars
                batched_features[key] = batch_tensors(*feature_list)  # (batch_size,)
        
        # Batch yields
        batched_yields = batch_tensors(*yields)  # (batch_size,)
        
        # Keep extras as list
        batched_extras = list(extras_list)
        
        return batched_features, batched_yields, batched_extras
    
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
    for batch_idx, (batched_features, yields, extras) in enumerate(train_loader):
        print(f"Batch {batch_idx}:")
        print(f"  Number of features: {len(batched_features)}")
        static_keys = [k for k, v in batched_features.items() if v.dim() == 1]
        temporal_keys = [k for k, v in batched_features.items() if v.dim() == 2]
        print(f"  Static features: {static_keys}")
        print(f"  Temporal features: {temporal_keys}")
        # Show shapes of first few features
        for i, (key, tensor) in enumerate(list(batched_features.items())[:5]):
            print(f"    {key}: shape {tensor.shape}")
        print(f"  Yields shape: {yields.shape}")  # (batch_size,)
        print(f"  Yields: {yields.tolist()[:5]}...")  # Show first 5
        print(f"  Extras (location_ids): {[e.get('location_id') for e in extras][:5]}...")
        print(f"  Extras (years): {[e.get('year') for e in extras][:5]}...")
        
        if batch_idx >= 2:  # Only show first 3 batches
            break
    
    # Example with wheat
    print("\n" + "="*60)
    print("Loading CY-Bench dataset (wheat, France)...")
    dataset_wheat = CYBenchYieldDataset("wheat_FR", root_dir='/gpfs/work4/0/prjs1788/CropBench/data/cybench/', split='train')
    print(f"Dataset size: {len(dataset_wheat)}")
    print(f"Crop: {dataset_wheat.crop}")
    print(f"Countries: {dataset_wheat.countries}")


if __name__ == "__main__":
    main()
