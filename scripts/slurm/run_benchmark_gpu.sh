#!/bin/bash
#SBATCH --job-name=cropbench_bench_gpu
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/benchmark_gpu_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/benchmark_gpu_%j.err
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=2-00:00:00

# Breizhcrop CropFM/ RF benchmarks. Adjust partitions/paths for your site.

echo "Job started at: $(date)"

source ~/.bashrc
conda activate cropbench

set -eo pipefail # put this after source activate to avoid bashrc errors
echo "Conda environment activated"

cd /gpfs/home2/vnedungadi/CropBench

# Seeds for Hydra multirun
export BENCHMARK_SEEDS="${BENCHMARK_SEEDS:-32,64,128,256,512}"
# Optional: shorten for debugging
# export EXTRA_ARGS="trainer.max_epochs=10"

# Easy include/exclude list (dataset/config_name)
GPU_EXPERIMENTS=(
  # "breizhcrop/rf"
  "breizhcrop/cropfm"
  # "breizhcrop/presto"        # excluded by design
)

experiment_list=$(IFS=,; echo "${GPU_EXPERIMENTS[*]}")
export EXPERIMENTS_LIST="${experiment_list}"

bash scripts/benchmark/run_benchmark_suite.sh gpu

echo "Job finished at: $(date)"
