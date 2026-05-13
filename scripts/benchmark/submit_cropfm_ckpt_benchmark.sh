# Submit CropFM experiments while sweeping different pretrained checkpoints.
# Each job overrides model.pretrained_ckpt_path from configs/model/cropfm.yaml.

# set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

# Comma-separated seeds. Override as needed:
#   BENCHMARK_SEEDS=32,64 ./scripts/benchmark/submit_cropfm_ckpt_benchmark.sh
BENCHMARK_SEEDS="${BENCHMARK_SEEDS:-32,64,128,256,512}"

# Optional extra Hydra overrides for every job
EXTRA_ARGS=()

# -------------------------------------------------------------------
# CropFM experiments list: "<exp_name> <use_gpu>"
# Keep only cropfm experiment configs here.
# -------------------------------------------------------------------
CROPFM_EXPERIMENTS=(
  "phenology/cropfm false"
  "breizhcrop/cropfm false"
)

# -------------------------------------------------------------------
# CropFM checkpoint paths to sweep.
# These are passed as model.pretrained_ckpt_path=<path>.
# -------------------------------------------------------------------
CROPFM_CKPTS=(
  "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_2/model_checkpoints/last.pt" # europe pretrain
  "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_europe_structured_masking/model_checkpoints/last.ckpt" # europe pretrain with structured masking
  "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_europe_structured_masking_75_enforced/model_checkpoints/last.ckpt" # europe pretrain with structured masking 75% enforced
  "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_2/model_checkpoints/last.ckpt" # contrastive run 2
  "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_no_decoders/model_checkpoints/last.ckpt" # contrastive run no decoders
  "/home/vnedungadi/CropFM/experiments/pretrain/contrastive_run_no_cls/model_checkpoints/last.ckpt" # contrastive run no cls
  "/home/vnedungadi/CropFM/experiments/pretrain/dual_decoder_run/model_checkpoints/last.ckpt" # dual decoder run
  "/home/vnedungadi/CropFM/experiments/pretrain/dual_decoder_run_no_cls/model_checkpoints/last.ckpt" # dual decoder run no cls


  "/home/vnedungadi/CropFM/experiments/pretrain/base_pretrain_run_global/model_checkpoints/last.pt" # global pretrain
  "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_global_structured_masking/model_checkpoints/last-v1.ckpt" # global pretrain with structured masking
  "/home/vnedungadi/CropFM/experiments/pretrain/pretrain_run_global_structured_masking_100_epochs/model_checkpoints/last.ckpt" # global pretrain with structured masking - 100 epochs


)

IFS=',' read -r -a seeds <<< "${BENCHMARK_SEEDS}"

echo "Submitting CropFM checkpoint benchmark matrix..."
echo "Seeds: ${BENCHMARK_SEEDS}"
echo "Experiments: ${#CROPFM_EXPERIMENTS[@]}"
echo "Checkpoint paths: ${#CROPFM_CKPTS[@]}"

for entry in "${CROPFM_EXPERIMENTS[@]}"; do
  read -r exp_name use_gpu <<< "${entry}"

  if [[ -z "${exp_name}" || -z "${use_gpu}" ]]; then
    echo "Skipping malformed experiment entry: '${entry}'" >&2
    continue
  fi

  case "${use_gpu}" in
    true|TRUE|1|yes|YES)
      slurm_script="scripts/slurm/run_gpu_single.sh"
      ;;
    false|FALSE|0|no|NO)
      slurm_script="scripts/slurm/run_all_single.sh"
      ;;
    *)
      echo "Invalid use_gpu value '${use_gpu}' for exp_name '${exp_name}'. Use true/false." >&2
      exit 1
      ;;
  esac

  for ckpt_path in "${CROPFM_CKPTS[@]}"; do
    [[ -z "${ckpt_path}" ]] && continue
    for seed in "${seeds[@]}"; do
      [[ -z "${seed}" ]] && continue
      echo "sbatch ${slurm_script} ${exp_name} ${seed} model.pretrained_ckpt_path=${ckpt_path} ${EXTRA_ARGS[*]:-}"
      sbatch "${slurm_script}" "${exp_name}" "${seed}" \
        "model.pretrained_ckpt_path=${ckpt_path}" \
        "${EXTRA_ARGS[@]}"
    done
  done
done

echo "All CropFM checkpoint benchmark jobs submitted."
