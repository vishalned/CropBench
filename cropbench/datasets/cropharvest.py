#!/usr/bin/env python3
"""Export CropHarvest label + lat/lon via TorchGeo dataset and labels.geojson.
0 -> no crop
1 -> some crop (but no multi-class)
2+ -> some crop (multi-class)

Monthly timesteps -> 12 time steps
Number of features -> 18

## lat lon in labels.geojson

Index(['harvest_date', 'planting_date', 'label', 'classification_label',
       'index', 'is_crop', 'lat', 'lon', 'dataset', 'collection_date',
       'export_end_date', 'externally_contributed_dataset', 'is_test',
       'geometry'],
      dtype='str')
>>> 

if you load it using json, then its in faetures -> properties -> lat and lon

"""

import argparse
from pathlib import Path
import torch

import geopandas as gpd
import h5py
import numpy as np
from shapely.geometry import Point
from tqdm import tqdm
import pandas as pd
from torchgeo.datasets import CropHarvest
from .base import BaseCropDataset


FEATURE_GROUPINGS = {
    "sentinel1": ["VV", "VH"],
    "sentinel2": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"],
    "meteo": ["temperature_2m", "total_precipitation"],
    "elevation": ["elevation", "slope"],
    "ndvi": ["NDVI"],
}

MONTHLY_DATES = torch.tensor([
    20200101, 20200201, 20200301, 20200401, 20200501, 20200601,
    20200701, 20200801, 20200901, 20201001, 20201101, 20201201
], dtype=torch.long)

class CropHarvestDataset(BaseCropDataset):
    """
    Band Names: (
        'VV', 'VH', 
        'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12', 
        'temperature_2m', 'total_precipitation', 
        'elevation', 'slope', 
        'NDVI'
        )
    """
    def __init__(
        self, root_dir: str, 
        country: str = None, 
        country_shapefile: str = None,
        split: str = "train",
        ):
        
        self.root_dir = root_dir
        self.country = country
        self.country_shapefile = country_shapefile
        self.split = split
        self.dataset = CropHarvest(self.root_dir, download=False, checksum=False)
        self.band_names = self.dataset.all_bands
        self.labels = self.dataset.labels
        # ---- Resolve optional country geometry ----
        self.country_geometry = None

        if self.country is not None:
            countries = gpd.read_file(str(self.country_shapefile))
            match = countries[countries["NAME_EN"] == self.country]
            if len(match) != 1:
                raise RuntimeError(f"Country '{self.country}' not found uniquely in shapefile.")
            self.country_geometry = match.geometry.iloc[0]
        # ---- Build metadata table once (no expensive sample reads) ----
        files_df = pd.DataFrame(self.dataset.files).rename(
            columns={"index": "sample_index", "dataset": "sample_dataset"}
        )
        files_df["sample_index"] = files_df["sample_index"].astype(int)
        files_df["sample_dataset"] = files_df["sample_dataset"].astype(str)
        files_df["dataset_idx"] = np.arange(len(files_df), dtype=np.int64)
        labels_df = self.labels.rename(
            columns={
                "properties.index": "sample_index",
                "properties.dataset": "sample_dataset",
                "properties.lon": "lon",
                "properties.lat": "lat",
                "properties.is_crop": "is_crop",
                "properties.label": "label_name",
            }
        )[
            ["sample_index", "sample_dataset", "lon", "lat", "is_crop", "label_name"]
        ].copy()
        labels_df["sample_index"] = labels_df["sample_index"].astype(int)
        labels_df["sample_dataset"] = labels_df["sample_dataset"].astype(str)
        labels_df["lon"] = labels_df["lon"].astype(float)
        labels_df["lat"] = labels_df["lat"].astype(float)
        labels_df["is_crop"] = labels_df["is_crop"].astype(int)
        # Keep rows that map to actual dataset samples.
        self.meta = files_df.merge(
            labels_df,
            on=["sample_index", "sample_dataset"],
            how="inner",
            validate="one_to_one",
        )

        # ---- Region filter (vectorized) ----
        mask = np.ones(len(self.meta), dtype=bool)
        if self.country_geometry is not None:
            points = gpd.points_from_xy(self.meta["lon"], self.meta["lat"])
            mask &= gpd.GeoSeries(points, crs="EPSG:4326").within(self.country_geometry).to_numpy()
        # Future filters can stack here, e.g.
        # mask &= (self.meta["is_crop"] == 1)
        # mask &= (self.meta["sample_dataset"] == "some_split_name")
        self.meta_masked = self.meta.loc[mask].reset_index(drop=True)
        self._indices = self.meta_masked["dataset_idx"].to_numpy(dtype=np.int64)
        # ---- Subsample classes based on filtered region ----
        # Keep your "None"/"Other" convention, then append observed label names.
        observed = (
            self.meta_masked["label_name"]
            .dropna()
            .astype(str)
            .loc[lambda s: ~s.isin(["None", "Other"])]
            .unique()
            .tolist()
        )
        observed = sorted(observed)
        self.classes = np.array(["None", "Other", *observed], dtype=object)
        # Optional lookup if you still need it elsewhere
        self.labels_lookup = {
            (int(r.sample_index), str(r.sample_dataset)): (float(r.lon), float(r.lat), int(r.is_crop))
            for r in self.meta_masked.itertuples(index=False)
        }

        self.class_to_idx = {name: i for i, name in enumerate(self.classes.tolist())}
        self.global_label_names = self.dataset.classes.tolist()

        # --- MAIZE VS REST & REMOVE NONE ---
        # Filter out "None" class samples
        valid_mask = self.meta_masked["label_name"] != "None"
        self.meta_masked = self.meta_masked[valid_mask].reset_index(drop=True)
        self._indices = self.meta_masked["dataset_idx"].to_numpy(dtype=np.int64)

        self.labels_lookup = {
            (int(r.sample_index), str(r.sample_dataset)): (float(r.lon), float(r.lat), int(r.is_crop))
            for r in self.meta_masked.itertuples(index=False)
        }

        # Group into Maize vs Rest
        self.classes = np.array(["Other", "Maize"], dtype=object)
        self.class_to_idx = {
            name: 1 if str(name).lower() == "maize" else 0
            for name in self.class_to_idx.keys()
        }

        # --- SPLIT LOGIC ---
        # Deterministically shuffle and split into 70% train, 15% val, 15% test
        shuffled_meta = self.meta_masked.sample(frac=1, random_state=42).reset_index(drop=True)
        
        n_samples = len(shuffled_meta)
        train_end = int(0.7 * n_samples)
        val_end = int(0.85 * n_samples)
        
        if self.split == "train":
            self.meta_masked = shuffled_meta.iloc[:train_end]
        elif self.split == "val":
            self.meta_masked = shuffled_meta.iloc[train_end:val_end]
        elif self.split == "test":
            self.meta_masked = shuffled_meta.iloc[val_end:]
        elif self.split == "all":
            pass # Keep all data if requested
        else:
            raise ValueError(f"Unknown split: {self.split}. Expected one of 'train', 'val', 'test', 'all'.")
            
        self.meta_masked = self.meta_masked.reset_index(drop=True)
        self._indices = self.meta_masked["dataset_idx"].to_numpy(dtype=np.int64)
        
        # update labels lookup to match the split
        self.labels_lookup = {
            (int(r.sample_index), str(r.sample_dataset)): (float(r.lon), float(r.lat), int(r.is_crop))
            for r in self.meta_masked.itertuples(index=False)
        }
        # -----------------------------------


    def __len__(self):
        return len(self._indices)

    def __getitem__(self, idx):
        import torch
        sample = self.dataset[int(self._indices[idx])]
        data = torch.as_tensor(sample["array"], dtype=torch.float32)
        label = sample["label"]

        global_label_name = self.global_label_names[int(label)]
        label = self.class_to_idx[global_label_name]

        data_grouped = {
            key: data[:, [self.band_names.index(f) for f in features]].transpose(0, 1)
            for key, features in FEATURE_GROUPINGS.items()
        }

        extras = {
            "date": MONTHLY_DATES,
            "feature_names": list(data_grouped.keys()),
            "feature_groupings": FEATURE_GROUPINGS
        }
        return data_grouped, label, extras

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def sequence_length(self) -> int:
        sample = self.dataset[int(self._indices[0])]
        return sample["array"].shape[0]
    
    @property
    def num_features(self) -> int:
        sample = self.dataset[int(self._indices[0])]
        return sample["array"].shape[1]





if __name__ == "__main__":
    dataset = CropHarvestDataset(
        root_dir="/gpfs/work4/0/prjs1788/CropBench/data/cropharvest/",
        country="Kenya",
        country_shapefile="extras/country_shapefile",
        split="train",
    )

    val_dataset = CropHarvestDataset(
        root_dir="/gpfs/work4/0/prjs1788/CropBench/data/cropharvest/",
        country="Kenya",
        country_shapefile="extras/country_shapefile",
        split="val",
    )

    test_dataset = CropHarvestDataset(
        root_dir="/gpfs/work4/0/prjs1788/CropBench/data/cropharvest/",
        country="Kenya",
        country_shapefile="extras/country_shapefile",
        split="test",
    )

    print(f"Train samples: {len(dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # count of unique classes
    for dataset, name in zip([dataset, val_dataset, test_dataset], ["Train", "Val", "Test"]):
        label_counts = {}
        for sample in tqdm(dataset, desc=f"Counting classes in {name}"):
            label = sample[1]
            label_counts[label] = label_counts.get(label, 0) + 1
        print(f"{name} class counts: {label_counts}")
        print(f"{name} number of classes: {dataset.num_classes}")

    exit()
    # print(dataset.band_names)

    # check the count of classes for kenya
    label_counts = {}
    for sample in tqdm(dataset):
        label = sample[1]
        label_counts[label] = label_counts.get(label, 0) + 1
    print(label_counts)
    print(f"Number of samples: {len(dataset)}")
    print(f"Number of classes: {dataset.num_classes}")
    print(f"Sequence length: {dataset.sequence_length}")
    print(f"Number of features: {dataset.num_features}")

    print(f"class names: {dataset.classes}")
    print(f"class to idx: {dataset.class_to_idx}")

    sample = dataset[0]
    data, label, extras = sample
    print(data.keys())
    print(label)
    print(extras)


