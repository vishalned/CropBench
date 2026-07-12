#!/bin/bash
#SBATCH --job-name=bench_gpu
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/bench_gpu_%A_%a.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/bench_gpu_%A_%a.err
#SBATCH --mem=128G
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00

TASK_FILE="${1:-}"

if [[ -z "${TASK_FILE}" ]]; then
  echo "Usage: sbatch $0 <task_file>" >&2
  exit 1
fi

if [[ ! -f "${TASK_FILE}" ]]; then
  echo "Error: Task file ${TASK_FILE} not found." >&2
  exit 1
fi

# 1-based index for sed (SLURM_ARRAY_TASK_ID is 0-based)
LINE_NUM=$((SLURM_ARRAY_TASK_ID + 1))

TOTAL_TASKS=$(wc -l < "${TASK_FILE}")
if [[ ${LINE_NUM} -gt ${TOTAL_TASKS} ]]; then
  echo "Task ID ${SLURM_ARRAY_TASK_ID} exceeds total tasks (${TOTAL_TASKS}). Exiting safely."
  exit 0
fi

ARGS=$(sed -n "${LINE_NUM}p" "${TASK_FILE}")

if [[ -z "${ARGS}" ]]; then
  echo "Warning: Line ${LINE_NUM} is empty. Exiting."
  exit 0
fi

echo "Job started at: $(date)"
start_ts=$(date +%s)

source ~/.bashrc
conda activate cropbench

cd /gpfs/home2/vnedungadi/CropBench

set -euo pipefail

echo "Running task ${SLURM_ARRAY_TASK_ID} from line ${LINE_NUM} of ${TASK_FILE}"
echo "Parameters: ${ARGS}"

eval "python -u train.py ${ARGS}"

echo "Job finished at: $(date)"
end_ts=$(date +%s)
elapsed=$(( end_ts - start_ts ))
echo "Job runtime: ${elapsed} seconds (~$((elapsed/60)) minutes)"
