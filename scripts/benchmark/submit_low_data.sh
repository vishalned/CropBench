#!/bin/bash
# Submit low-data regime experiments for CropFM + RF and baselines.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

# Single seed
SEED=42

# Subsample train sizes
SUB_SIZES=(50 100 200 500 1000)

# Pretrained checkpoints (only used when model is cropfm)
CKPT_PATHS=(
  # "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_global/model_checkpoints/last.pt"
  "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_2/model_checkpoints/last.pt"
  "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_europe_structured_masking/model_checkpoints/last.ckpt"
  "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_global_structured_masking/model_checkpoints/last-v1.ckpt"
  "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_2/model_checkpoints/last.ckpt"
)

# Datasets to evaluate (format: "dataset_folder [extra_arguments]")
DATASETS=(
  "cybench dataset.dataset_name=maize_DE"
  "cybench dataset.dataset_name=maize_SN"
  "cybench dataset.dataset_name=maize_US"
  "cropharvest"
  "phenology"
)

# Models to evaluate
MODELS=("cropfm")

# Slurm runner script
SLURM_SCRIPT="scripts/slurm/run_all_single.sh"

echo "Submitting low-data benchmark jobs..."

for dataset_entry in "${DATASETS[@]}"; do
  # Parse dataset folder name and extra arguments
  read -r ds_folder extra_args <<< "$dataset_entry"

  # Determine folder name suffix based on extra arguments (e.g. region for CyBench)
  region_suffix=""
  if [[ "$extra_args" =~ dataset\.dataset_name=([a-zA-Z0-9_]+) ]]; then
    region_val="${BASH_REMATCH[1]}"
    region_suffix="-${region_val##*_}" # e.g. -DE, -SN, -US
  fi

  for model_name in "${MODELS[@]}"; do
    exp_name="${ds_folder}/${model_name}"

    if [[ "$model_name" == "cropfm" ]]; then
      # CropFM loops through checkpoints and trains with model.finetune_method=rf
      for ckpt_path in "${CKPT_PATHS[@]}"; do
        ckpt_name=$(basename $(dirname $(dirname "$ckpt_path")))

        for sub_size in "${SUB_SIZES[@]}"; do
          RUN_DIR="outputs/exp-${ds_folder}${region_suffix}/cropfm/rf/${ckpt_name}/sub-${sub_size}/seed-${SEED}"

          echo "sbatch ${SLURM_SCRIPT} ${exp_name} ${SEED} sub-${sub_size}..."
          sbatch "${SLURM_SCRIPT}" "${exp_name}" "${SEED}" \
            ${extra_args} \
            "model.finetune_method=rf" \
            "model.pretrained_ckpt_path=${ckpt_path}" \
            "subsample.train=${sub_size}" \
            "hydra.run.dir=${RUN_DIR}"
        done
      done
    else
      # Baselines: rf, lstm, transformer
      for sub_size in "${SUB_SIZES[@]}"; do
        RUN_DIR="outputs/exp-${ds_folder}${region_suffix}/${model_name}/sub-${sub_size}/seed-${SEED}"

        echo "sbatch ${SLURM_SCRIPT} ${exp_name} ${SEED} sub-${sub_size}..."
        sbatch "${SLURM_SCRIPT}" "${exp_name}" "${SEED}" \
          ${extra_args} \
          "subsample.train=${sub_size}" \
          "hydra.run.dir=${RUN_DIR}"
      done
    fi
  done
done

echo "Jobs submission complete."
