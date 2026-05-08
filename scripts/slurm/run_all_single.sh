# this is a script used by the bash scripts in benchmark/ to submit a single job for a given experiment and seed

#!/bin/bash

#SBATCH --job-name=cropbench_single_cpu
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/single_cpu_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/single_cpu_%j.err
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --partition=rome
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00


EXP_NAME="${1:-}"
SEED="${2:-}"
shift 2 || true

if [[ -z "${EXP_NAME}" || -z "${SEED}" ]]; then
  echo "Usage: sbatch $0 <exp_name> <seed> [extra hydra overrides...]" >&2
  echo "Example: sbatch $0 cybench/cropfm 32 trainer.max_epochs=20" >&2
  exit 1
fi

echo "Job started at: $(date)"
start_ts=$(date +%s)

source ~/.bashrc
conda activate cropbench

cd /gpfs/home2/vnedungadi/CropBench

set -euo pipefail

echo "Running CPU benchmark for exp_name=${EXP_NAME}, seed=${SEED}"
python -u train.py \
  +experiment="${EXP_NAME}" \
  seed="${SEED}" \
  hydra.run.dir="outputs/\${now:%Y-%m-%d}/exp-${EXP_NAME}/seed-${SEED}/job-\${oc.env:SLURM_JOB_ID,local}" \
  "$@"

echo "Job finished at: $(date)"
end_ts=$(date +%s)
elapsed=$(( end_ts - start_ts ))
echo "Job runtime: ${elapsed} seconds (~$((elapsed/60)) minutes)"
