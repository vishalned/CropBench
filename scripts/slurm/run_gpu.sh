#!/bin/bash

#SBATCH --job-name=run_presto_baselines
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/run_presto_baselines_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/run_presto_baselines_%j.out
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=1-00:00:00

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
    "breizhcrop/presto"
    # "phenology/cropfm"
)

experiment_list=$(IFS=,; echo "${EXPERIMENTS[*]}")
echo "Running foundation-model baselines: $experiment_list"
python -u train.py -m +experiment="$experiment_list" batch_size=128
