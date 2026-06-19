from typing import Dict, List

# Global mapping from dataset class name -> which modalities are temporal/static.
# Adjust names to match your dataset __getitem__ outputs.
# the names are correspond to the FEATURE_GROUPINGS variable in each of the dataset class
MODALITY_ROLES: Dict[str, Dict[str, List[str]]] = {
    "CYBenchYieldDataset": {
        "temporal": ["meteo", "fpar", "ndvi", "soil_moisture"],
        "static": ["soil"],
    },
    "YieldMappingSwitzerlandDataset": {
        "temporal": ["sentinel2", "meteo"],
        "static": [],
    },
    "PhenologyTimeSeriesDataset": {
        "temporal": ["meteo"],
        "static": [],
    },
    "AfricaCropTypeMappingDataset": {
        "temporal": ["sentinel2", "sentinel1", "planet"],
        "static": [],
    },
    "BreizhCropDataset": {
        "temporal": ["sentinel2"],
        "static": [],
    },
    "CropHarvestDataset": {
        "temporal": ["sentinel2", "sentinel1", "meteo", "elevation", "ndvi"],
    },
    "YieldSATDataset": {
        "temporal": ["sentinel2", "weather"],
        "static": ["dem", "soil"],
    },
}
