#!/bin/bash

#SBATCH --job-name=naive_rf
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/naive_rf_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/naive_rf_%j.out
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --partition=rome
#SBATCH --cpus-per-task=4
#SBATCH --time=1-00:00:00

echo "Job started at:  $(date)"
start_ts=$(date +%s)

source ~/.bashrc
conda activate cropbench


python train_naive.py \
    dataset=breizhcrop \
    model=rf \
    model.task=classification \
    normalize=false

echo "Job finished at:  $(date)"
end_ts=$(date +%s)
elapsed=$(( end_ts - start_ts ))

echo "Job runtime: ${elapsed} seconds (~$((elapsed/60)) minutes)"


