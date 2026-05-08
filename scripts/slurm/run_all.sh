#!/bin/bash

#SBATCH --job-name=run_breizhcrop_rf
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/run_breizhcrop_rf_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/run_breizhcrop_rf_%j.err
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --partition=rome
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
    # "yieldmapping/rf"
    # "yieldmapping/lstm"
    # "yieldmapping/transformer"
    # "yieldmapping/cropfm"
    # "cybench/presto"
    # "phenology/presto"
    # "cybench/presto_adapter"
    "breizhcrop/rf"
    # "yieldmapping/cropfm"
    # "phenology/cropfm"
)

experiment_list=$(IFS=,; echo "${EXPERIMENTS[*]}")
echo "Running foundation-model baselines: $experiment_list"
# python -u train.py -m +experiment="$experiment_list" preprocessing.normalize.use_normalize=false preprocessing.temporal.use_temporal_freq=pad
python -u train.py -m +experiment="$experiment_list" log_level=DEBUG


# # ####### NEURAL NETWORKS #######
# EXPERIMENTS=(
#     "cybench/lstm"
#     "cybench/transformer"
#     "phenology/lstm"
#     "phenology/transformer"
#     "yieldmapping/lstm"
#     "yieldmapping/transformer"
# )
# experiment_list=$(IFS=,; echo "${EXPERIMENTS[*]}")
# echo "Running neural networks: $experiment_list"
# python train.py -m +experiment="$experiment_list"


echo "Job finished at:  $(date)"
end_ts=$(date +%s)
elapsed=$(( end_ts - start_ts ))

echo "Job runtime: ${elapsed} seconds (~$((elapsed/60)) minutes)"

