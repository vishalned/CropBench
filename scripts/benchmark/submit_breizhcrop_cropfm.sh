#!/bin/bash
# Submit BreizhCrop CropFM experiments with different checkpoints and finetuning methods.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

# Seeds to sweep
BENCHMARK_SEEDS="${BENCHMARK_SEEDS:-32,64,128,256,512}"
IFS=',' read -r -a SEEDS <<< "${BENCHMARK_SEEDS}"

# Finetuning methods
METHODS=("full" "rf")

# Pretrained checkpoints
CKPT_PATHS=(
  "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_2/model_checkpoints/last.ckpt" # contrastive_run_2
  "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_2/model_checkpoints/last.pt" # europe pretrain
  "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_europe_structured_masking/model_checkpoints/last.ckpt" # europe pretrain with structured masking
  "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_global/model_checkpoints/last.pt" # global pretrain
  "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_global_structured_masking/model_checkpoints/last-v1.ckpt" # global pretrain with structured masking
)

EXP_NAME="breizhcrop/cropfm"

echo "Submitting benchmark for ${EXP_NAME}..."
echo "Seeds: ${BENCHMARK_SEEDS}"

for method in "${METHODS[@]}"; do
  # Determine slurm script (GPU for breizhcrop full, CPU otherwise)
  if [[ "${method}" == "full" ]]; then
    slurm_script="scripts/slurm/run_gpu_single.sh"
  else
    slurm_script="scripts/slurm/run_all_single.sh"
  fi

  for ckpt_path in "${CKPT_PATHS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      # Extract ckpt name for folder naming
      ckpt_name=$(basename $(dirname $(dirname "$ckpt_path")))

      # Build a descriptive run directory
      RUN_DIR="outputs/\${now:%Y-%m-%d}/exp-${EXP_NAME}/${method}/${ckpt_name}/seed-${seed}/job-\${oc.env:SLURM_JOB_ID,local}"

      echo "sbatch ${slurm_script} ${EXP_NAME} ${seed} model.finetune_method=${method} model.pretrained_ckpt_path=${ckpt_path}"
      sbatch "${slurm_script}" "${EXP_NAME}" "${seed}" \
        "model.finetune_method=${method}" \
        "model.pretrained_ckpt_path=${ckpt_path}" \
        "hydra.run.dir=${RUN_DIR}"
    done
  done
done

echo "All ${EXP_NAME} jobs submitted."
