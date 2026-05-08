#!/bin/bash

#SBATCH --job-name=tmp_download
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/tmp_download_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/tmp_download_%j.err
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --partition=rome
#SBATCH --cpus-per-task=4
#SBATCH --time=1-00:00:00

echo "Job started at:  $(date)"
start_ts=$(date +%s)

source ~/.bashrc
conda activate cropbench

# python train_naive.py -m +experiment=phenology/gdd,phenology/rf,phenology/xgboost
# python train_fm.py -m +experiment=cybench/transformer model=cropfm
# python train_fm.py -m +experiment=africa/southsudan model=cropfm

python -u tmp_download.py

echo "Job finished at:  $(date)"
end_ts=$(date +%s)
elapsed=$(( end_ts - start_ts ))

echo "Job runtime: ${elapsed} seconds (~$((elapsed/60)) minutes)"


