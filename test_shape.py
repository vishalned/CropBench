import sys
sys.path.append('.')
import torch
from cropbench.datasets.cropharvest import CropHarvestDataset

d = CropHarvestDataset('/gpfs/work4/0/prjs1788/CropBench/data/cropharvest/', country='Kenya', country_shapefile='extras/country_shapefile/')
print("Array shape from dataset:", d[0][0]['sentinel2'].shape)
