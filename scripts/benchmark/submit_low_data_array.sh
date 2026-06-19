#!/bin/bash
# Submit low-data regime experiments for CropFM + RF and baselines using Slurm arrays.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

# Three seeds to sweep
# SEEDS=(42 43 44)
SEEDS=(42)

# Subsample train sizes (supports absolute counts and ratios/percentages)
# SUB_SIZES=(50 100 0.5 1.0)
SUB_SIZES=(1.0)

# Pretrained checkpoint overrides variables
CKPT_OVERRIDE_DEPTH2_EMB128="model.encoder_depth=2 model.embedding_dim=128"
CKPT_OVERRIDE_DEPTH2_EMB64="model.encoder_depth=2 model.embedding_dim=64"

# Pretrained checkpoints (only used when model is cropfm)
# Format: "checkpoint_path [overrides]"
CKPT_PATHS=(
  # "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_clean_global_depth2_emb128_randommasking_softcontrastive_sigma5/model_checkpoints/last.ckpt ${CKPT_OVERRIDE_DEPTH2_EMB128}"
  # "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_clean_global/model_checkpoints/last.ckpt"
  # "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_clean_global_depth2_emb128/model_checkpoints/last-v1.ckpt ${CKPT_OVERRIDE_DEPTH2_EMB128}"
  # "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_global_depth2_emb128_randommasking/model_checkpoints/last.ckpt ${CKPT_OVERRIDE_DEPTH2_EMB128}"
  # "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_global_depth2_emb128_structuredmasking/model_checkpoints/last.ckpt ${CKPT_OVERRIDE_DEPTH2_EMB128}"
  # "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_clean_global_depth2_emb128_randommasking_softcontrastive_sigma5_circular/model_checkpoints/last.ckpt ${CKPT_OVERRIDE_DEPTH2_EMB128}"
  # "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_global_depth2_emb64/model_checkpoints/last.ckpt ${CKPT_OVERRIDE_DEPTH2_EMB64}"
  # "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_global/model_checkpoints/last.pt"
  # "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_2/model_checkpoints/last.pt"
  # "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_europe_structured_masking/model_checkpoints/last.ckpt"
  "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_global_structured_masking/model_checkpoints/last-v1.ckpt"
  # "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_2/model_checkpoints/last.ckpt"
)

# Datasets to evaluate (format: "dataset_folder [extra_arguments]")
DATASETS=(
  # "cybench dataset.dataset_name=maize_DE"
  # "cybench dataset.dataset_name=maize_SN"
  # "cybench dataset.dataset_name=maize_US"
  # "cropharvest"
  # "phenology"
  "yieldsat"
)

# Models to evaluate (can be cropfm and/or baselines: rf, lstm, transformer)
MODELS=("cropfm")

# Finetune methods to test for cropfm (e.g. rf, linear_probing, full)
FINETUNE_METHODS=("rf")

# Helper function to get overrides for specific finetune methods
get_finetune_overrides() {
  local method="$1"
  case "${method}" in
    "linear_probing")
      # Warmup epochs = 0, Learning rate = 2e-3
      echo "trainer.warmup_epochs=0 trainer.lr=2e-3"
      ;;
    *)
      # No overrides for rf or other methods
      echo ""
      ;;
  esac
}

# Slurm array runner script
SLURM_SCRIPT="scripts/slurm/run_low_data_array.sh"

echo "Submitting low-data benchmark jobs using Slurm arrays (seeds: ${SEEDS[*]})..."

# Ensure tasks directory exists
mkdir -p outputs/tasks

for dataset_entry in "${DATASETS[@]}"; do
  # Parse dataset folder name and extra arguments
  read -r ds_folder extra_args <<< "$dataset_entry"

  # Determine folder name suffix based on extra arguments (e.g. region for CyBench)
  region_suffix=""
  if [[ "$extra_args" =~ dataset\.dataset_name=([a-zA-Z0-9_]+) ]]; then
    region_val="${BASH_REMATCH[1]}"
    region_suffix="-${region_val##*_}" # e.g. -DE, -SN, -US
  fi

  # Clean dataset name for filenames
  ds_clean="${ds_folder}${region_suffix}"

  for model_name in "${MODELS[@]}"; do
    exp_name="${ds_folder}/${model_name}"
    task_file="outputs/tasks/low_data_${ds_clean}_${model_name}.txt"

    # Clear the task file before writing
    > "${task_file}"
    task_count=0

    if [[ "$model_name" == "cropfm" ]]; then
      # CropFM loops through finetune methods, checkpoints, subset sizes, and seeds
      for method in "${FINETUNE_METHODS[@]}"; do
        method_overrides=$(get_finetune_overrides "${method}")
        
        # Build overrides string prefix with a space if non-empty
        overrides_line=""
        if [[ -n "${method_overrides}" ]]; then
          overrides_line=" ${method_overrides}"
        fi

        for ckpt_entry in "${CKPT_PATHS[@]}"; do
          # Parse path and overrides
          read -r ckpt_path ckpt_overrides <<< "${ckpt_entry}"
          if [[ "${ckpt_path}" == "pretrained_ckpt_path:" ]]; then
            read -r ckpt_path ckpt_overrides <<< "${ckpt_overrides}"
          fi
          ckpt_name=$(basename $(dirname $(dirname "$ckpt_path")))

          # Build overrides string prefix with a space if non-empty
          ckpt_overrides_line=""
          if [[ -n "${ckpt_overrides}" ]]; then
            ckpt_overrides_line=" ${ckpt_overrides}"
          fi

          for sub_size in "${SUB_SIZES[@]}"; do
            for seed in "${SEEDS[@]}"; do
              RUN_DIR="outputs/exp-${ds_folder}${region_suffix}/cropfm/${method}/${ckpt_name}/sub-${sub_size}/seed-${seed}"
              
              # Append train.py command arguments to task file
              echo "+experiment=${exp_name} seed=${seed} ${extra_args} model.finetune_method=${method}${overrides_line}${ckpt_overrides_line} model.pretrained_ckpt_path=${ckpt_path} subsample.train=${sub_size} hydra.run.dir=${RUN_DIR}" >> "${task_file}"
              ((task_count++))
            done
          done
        done
      done
    else
      # Baselines: rf, lstm, transformer
      for sub_size in "${SUB_SIZES[@]}"; do
        for seed in "${SEEDS[@]}"; do
          RUN_DIR="outputs/exp-${ds_folder}${region_suffix}/${model_name}/sub-${sub_size}/seed-${seed}"
          
          # Append train.py command arguments to task file
          echo "+experiment=${exp_name} seed=${seed} ${extra_args} subsample.train=${sub_size} hydra.run.dir=${RUN_DIR}" >> "${task_file}"
          ((task_count++))
        done
      done
    fi

    # Submit the Slurm array job if tasks exist
    if [[ ${task_count} -gt 0 ]]; then
      max_idx=$((task_count - 1))
      
      echo "Submitting array job for ${exp_name} with ${task_count} tasks (array indices: 0-${max_idx})..."
      sbatch --array=0-${max_idx} "${SLURM_SCRIPT}" "${task_file}"
    fi
  done
done

echo "Jobs submission complete."
