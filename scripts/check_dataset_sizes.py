import os
import sys

# Ensure workspace is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

def check_cybench():
    print("\n=== CYBench ===")
    try:
        from cropbench.datasets import CYBenchYieldDataset
        root_dir = "/gpfs/work4/0/prjs1788/CropBench/data/cybench"
        if not os.path.exists(root_dir):
            print(f"Path does not exist: {root_dir}")
            return
        
        datasets_to_check = ["maize_DE", "maize_US", "maize_SN"]
        for dataset_name in datasets_to_check:
            print(f"\nChecking dataset: {dataset_name}")
            # Instantiate once to extract year split information
            try:
                ds_info = CYBenchYieldDataset(dataset_name=dataset_name, root_dir=root_dir, split="train")
                print(f"  All years: {ds_info.all_years}")
                print(f"  Train years: {ds_info.train_years}")
                print(f"  Val years  : {ds_info.val_years}")
                print(f"  Test years : {ds_info.test_years}")
            except Exception as e:
                print(f"  Failed to load base info: {e}")
                continue
                
            for split in ["train", "val", "test"]:
                try:
                    ds = CYBenchYieldDataset(dataset_name=dataset_name, root_dir=root_dir, split=split)
                    print(f"  {split} size: {len(ds)}")
                except Exception as e:
                    print(f"  Failed to load split {split}: {e}")
    except Exception as e:
        print(f"Import/setup error: {e}")


def check_yieldmapping():
    print("\n=== Swiss Yield Mapping ===")
    try:
        from cropbench.datasets import YieldMappingSwitzerlandDataset
        root_dir = "/gpfs/work4/0/prjs1788/CropBench/data/yieldmapping"
        if not os.path.exists(root_dir):
            print(f"Path does not exist: {root_dir}")
            return
        
        for crop in ["ww", "cereals"]:
            for split in ["train", "val", "test"]:
                try:
                    ds = YieldMappingSwitzerlandDataset(root_dir=root_dir, crop_name=crop, split=split)
                    print(f"{crop} {split} size: {len(ds)}")
                except Exception as e:
                    print(f"Failed to load {crop} for split {split}: {e}")
    except Exception as e:
        print(f"Import/setup error: {e}")

def check_phenology():
    print("\n=== PEP725 Phenology ===")
    try:
        from cropbench.datasets import PhenologyTimeSeriesDataset
        root_dir = "/gpfs/work4/0/prjs1788/CropBench/data/phenology"
        if not os.path.exists(root_dir):
            print(f"Path does not exist: {root_dir}")
            return
        
        for split in ["train", "val", "test"]:
            try:
                ds = PhenologyTimeSeriesDataset(root_dir=root_dir, crop_name="maize", country="de", split=split)
                print(f"maize_de {split} size: {len(ds)}")
            except Exception as e:
                print(f"Failed to load maize_de for split {split}: {e}")
    except Exception as e:
        print(f"Import/setup error: {e}")

def check_breizhcrop():
    print("\n=== BreizhCrop ===")
    try:
        from cropbench.datasets import BreizhCropDataset
        root_dir = "/gpfs/work4/0/prjs1788/CropBench/data/breizhcrops_dataset/"
        if not os.path.exists(root_dir):
            print(f"Path does not exist: {root_dir}")
            return
        
        for split in ["train", "val", "test"]:
            try:
                ds = BreizhCropDataset(root_dir=root_dir, split=split, level="L2A")
                print(f"{split} size: {len(ds)}")
            except Exception as e:
                print(f"Failed to load split {split}: {e}")
    except Exception as e:
        print(f"Import/setup error: {e}")

def check_cropharvest():
    print("\n=== CropHarvest ===")
    try:
        from cropbench.datasets import CropHarvestDataset
        root_dir = "/gpfs/work4/0/prjs1788/CropBench/data/cropharvest/"
        country_shapefile = "/home/vnedungadi/CropBench/extras/country_shapefile/"
        if not os.path.exists(root_dir):
            print(f"Path does not exist: {root_dir}")
            return
        
        for split in ["train", "val", "test"]:
            try:
                ds = CropHarvestDataset(root_dir=root_dir, country="Kenya", country_shapefile=country_shapefile, split=split)
                print(f"Kenya {split} size: {len(ds)}")
            except Exception as e:
                print(f"Failed to load Kenya for split {split}: {e}")
    except Exception as e:
        print(f"Import/setup error: {e}")

def check_yieldsat():
    print("\n=== YieldSAT ===")
    try:
        from cropbench.datasets import YieldSATDataset
        root_dir = "/projects/prjs1788/CropBench/data/yieldsat/Preprocessed"
        if not os.path.exists(root_dir):
            alt_root = "/gpfs/work4/0/prjs1788/CropBench/data/yieldsat/Preprocessed"
            if os.path.exists(alt_root):
                root_dir = alt_root
            else:
                print(f"Path does not exist: {root_dir} or {alt_root}")
                return
        
        for split in ["train", "val", "test"]:
            try:
                ds = YieldSATDataset(root=root_dir, country="Argentina", crop="corn", split=split)
                print(f"Argentina corn {split} size: {len(ds)}")
            except Exception as e:
                print(f"Failed to load Argentina corn for split {split}: {e}")
    except Exception as e:
        print(f"Import/setup error: {e}")

def check_africa():
    print("\n=== Africa Crop Type Mapping ===")
    try:
        try:
            from cropbench.datasets import AfricaCropTypeMappingDataset
        except ImportError:
            print("AfricaCropTypeMappingDataset not in cropbench.datasets.")
            return
            
        root_dir = "/gpfs/work4/0/prjs1788/CropBench/data/africa_crop_type_mapping_v1.0/"
        if not os.path.exists(root_dir):
            print(f"Path does not exist: {root_dir}")
            return
        
        for split in ["train", "val", "test"]:
            try:
                ds = AfricaCropTypeMappingDataset(
                    root_dir=root_dir,
                    country="ghana",
                    split=split,
                    modalities=["sentinel2"],
                )
                print(f"ghana {split} size: {len(ds)}")
            except Exception as e:
                print(f"Failed to load ghana for split {split}: {e}")
    except Exception as e:
        print(f"Import/setup error: {e}")

if __name__ == "__main__":
    check_cybench()
    check_yieldmapping()
    check_phenology()
    check_breizhcrop()
    check_cropharvest()
    check_yieldsat()
    check_africa()
