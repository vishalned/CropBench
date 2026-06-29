#!/bin/bash

#SBATCH --job-name=run_yieldsat_rf
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/run_yieldsat_rf_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/run_yieldsat_rf_%j.err
#SBATCH --ntasks=1
#SBATCH --mem=128G
#SBATCH --partition=rome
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
    # "breizhcrop/rf"
    "yieldsat/cropfm"
    # "yieldmapping/cropfm"
    # "phenology/cropfm"
)

experiment_list=$(IFS=,; echo "${EXPERIMENTS[*]}")
echo "Running foundation-model baselines: $experiment_list"
# python -u train.py -m +experiment="$experiment_list" preprocessing.normalize.use_normalize=false preprocessing.temporal.use_temporal_freq=pad
python -u train.py -m +experiment="$experiment_list" batch_size=512 model.finetune_method=full trainer.stage2.lr=1e-4 trainer.warmup_epochs=0 trainer.max_epochs=50



echo "Job finished at:  $(date)"
end_ts=$(date +%s)
elapsed=$(( end_ts - start_ts ))

echo "Job runtime: ${elapsed} seconds (~$((elapsed/60)) minutes)"

