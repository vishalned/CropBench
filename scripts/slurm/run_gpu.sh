#!/bin/bash

#SBATCH --job-name=run_breizhcrop_cropfm
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/run_breizhcrop_cropfm_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/run_breizhcrop_cropfm_%j.err
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00

echo "Job started at:  $(date)"
start_ts=$(date +%s)

source ~/.bashrc
conda activate cropbench
####### NAIVE BASELINES #######
EXPERIMENTS=(
    # "cybench/linear"
    # "cybench/rf"
    # "cybench/xgboost"
    # "phenology/gdd"
    # "phenology/rf"
    # "phenology/xgboost"
    # "yieldmapping/rf"
    # "breizhcrop/rf"
    # "africa/southsudan_rf"
    # "africa/ghana_rf"
    # "cybench/lstm"
    # "cybench/transformer"
    # "phenology/lstm"
    # "phenology/transformer"
    # "yieldmapping/lstm"
    # "yieldmapping/transformer"
    # "cybench/cropfm"
    "breizhcrop/cropfm"
    # "phenology/cropfm"
)

experiment_list=$(IFS=,; echo "${EXPERIMENTS[*]}")
echo "Running foundation-model baselines: $experiment_list"
python -u train.py -m +experiment="$experiment_list" batch_size=512 subsample.train=50000 subsample.val=50000 subsample.test=50000 num_workers=8
