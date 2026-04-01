#!/bin/bash
#SBATCH --job-name=cropbench_bench_cpu
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/benchmark_cpu_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/benchmark_cpu_%j.err
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --partition=rome
#SBATCH --cpus-per-task=4
#SBATCH --time=2-00:00:00

# CY-Bench + Phenology sweeps (CPU). Walltime may need extension for full CropFM grid.


echo "Job started at: $(date)"
source ~/.bashrc
conda activate cropbench


set -eo pipefail # put this after source activate to avoid bashrc errors

echo "Conda environment activated"

cd /gpfs/home2/vnedungadi/CropBench

# Seeds for Hydra multirun
export BENCHMARK_SEEDS="${BENCHMARK_SEEDS:-32,64,128,256,512}"
# Optional fast dev:
# export EXTRA_ARGS="trainer.max_epochs=15 log_level=WARNING"

# Easy include/exclude list (dataset/config_name)
CPU_EXPERIMENTS=(
  # --- CYBench ---
  "cybench/linear"
  "cybench/rf"
  "cybench/lstm"
  "cybench/transformer"
  "cybench/xgboost"
  "cybench/cropfm"

  # --- Phenology ---
  "phenology/mean"
  "phenology/gdd"
  "phenology/rf"
  "phenology/lstm"
  "phenology/transformer"
  "phenology/xgboost"
  "phenology/cropfm"
)

experiment_list=$(IFS=,; echo "${CPU_EXPERIMENTS[*]}")
export EXPERIMENTS_LIST="${experiment_list}"

bash scripts/benchmark/run_benchmark_suite.sh cpu

echo "Job finished at: $(date)"
