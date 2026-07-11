#!/bin/bash
#SBATCH --job-name=cropbench_low_data
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/low_data_%A_%a.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/low_data_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --partition=rome
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-99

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

# Check if task ID exceeds the number of lines in the task file
TOTAL_TASKS=$(wc -l < "${TASK_FILE}")
if [[ ${LINE_NUM} -gt ${TOTAL_TASKS} ]]; then
  echo "Task ID ${SLURM_ARRAY_TASK_ID} (line ${LINE_NUM}) exceeds total tasks (${TOTAL_TASKS}) in ${TASK_FILE}. Exiting safely."
  exit 0
fi

ARGS=$(sed -n "${LINE_NUM}p" "${TASK_FILE}")

if [[ -z "${ARGS}" ]]; then
  echo "Warning: Line ${LINE_NUM} of ${TASK_FILE} is empty. Exiting."
  exit 0
fi

echo "Job started at: $(date)"
start_ts=$(date +%s)

source ~/.bashrc
conda activate cropbench

cd /gpfs/home2/vnedungadi/CropBench

set -euo pipefail

echo "Running low-data task ${SLURM_ARRAY_TASK_ID} from line ${LINE_NUM} of ${TASK_FILE}"
echo "Command parameters: ${ARGS}"

# Execute train.py with the arguments on that line
eval "python -u train.py ${ARGS}"

echo "Job finished at: $(date)"
end_ts=$(date +%s)
elapsed=$(( end_ts - start_ts ))
echo "Job runtime: ${elapsed} seconds (~$((elapsed/60)) minutes)"
