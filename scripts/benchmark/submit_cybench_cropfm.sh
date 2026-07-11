#!/bin/bash
# Submit CYBench CropFM experiments with different checkpoints, finetuning methods, and regions.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

# Seeds to sweep
BENCHMARK_SEEDS="${BENCHMARK_SEEDS:-32,64,128,256,512}"
IFS=',' read -r -a SEEDS <<< "${BENCHMARK_SEEDS}"

# Finetuning methods
METHODS=("full")

# CYBench Regions
REGIONS=("maize_DE" "maize_RO" "maize_SN" "maize_US")

# Pretrained checkpoints
CKPT_PATHS=(
  # "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_clean_global_depth2_emb128/model_checkpoints/last-v1.ckpt"
  "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_clean_global_depth2_emb128_randommasking_softcontrastive/model_checkpoints/last.ckpt"

  # "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_2/model_checkpoints/last.ckpt" # contrastive_run_2
  # "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_2/model_checkpoints/last.pt" # europe pretrain
  # "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_europe_structured_masking/model_checkpoints/last.ckpt" # europe pretrain with structured masking
  # "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_global/model_checkpoints/last.pt" # global pretrain
  # "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_global_structured_masking/model_checkpoints/last-v1.ckpt" # global pretrain with structured masking
)

EXP_NAME="cybench/cropfm"
slurm_script="scripts/slurm/run_all_single.sh" # Always CPU for cybench

echo "Submitting benchmark for ${EXP_NAME} across regions: ${REGIONS[*]}"
echo "Seeds: ${BENCHMARK_SEEDS}"

for region in "${REGIONS[@]}"; do
  # Extract country code (e.g. DE from maize_DE)
  country_code="${region##*_}"
  
  for method in "${METHODS[@]}"; do
    for ckpt_path in "${CKPT_PATHS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        # Extract ckpt name for folder naming
        ckpt_name=$(basename $(dirname $(dirname "$ckpt_path")))
        
        # Build a descriptive run directory. 
        # Format: exp-{exp_name}-{country_code}/{method}/{ckpt_name}/seed-{seed}/...
        RUN_DIR="outputs/\${now:%Y-%m-%d}/exp-${EXP_NAME}-${country_code}/${method}/${ckpt_name}/seed-${seed}/job-\${oc.env:SLURM_JOB_ID,local}"
        
        # Skip if metrics.json exists for this specific experiment configuration
        if ls outputs/*/exp-${EXP_NAME}-${country_code}/${method}/${ckpt_name}/seed-${seed}/*/metrics.json &> /dev/null; then
          echo "Skipping ${region} ${method} ${ckpt_name} seed ${seed} - already completed."
          continue
        fi

        echo "sbatch ${slurm_script} ${EXP_NAME} ${seed} dataset.dataset_name=${region} model.finetune_method=${method} ..."
        sbatch "${slurm_script}" "${EXP_NAME}" "${seed}" \
          "dataset.dataset_name=${region}" \
          "model.finetune_method=${method}" \
          "model.pretrained_ckpt_path=${ckpt_path}" \
          "hydra.run.dir=${RUN_DIR}" \
          "model.embedding_dim=128" \
          "model.encoder_depth=2" \
          "model.max_sequence_length=256"
      done
    done
  done
done

echo "All ${EXP_NAME} jobs submitted."
