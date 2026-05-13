# Submit one Slurm job per (exp_name, seed), selecting CPU/GPU script via a boolean flag.

# set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

# Comma-separated seeds. Override when needed:
#   BENCHMARK_SEEDS=32,64,128 ./scripts/benchmark/submit_full_benchmark.sh
BENCHMARK_SEEDS="${BENCHMARK_SEEDS:-32,64,128,256,512}"

# Optional extra Hydra overrides passed through to each sbatch job.
# Example:
#   EXTRA_ARGS=("trainer.max_epochs=20" "log_level=DEBUG")
# EXTRA_ARGS=("model.finetune_method=rf")
EXTRA_ARGS=()

# -------------------------------------------------------------------
# Benchmarks list: "<exp_name> <use_gpu>"
# - use_gpu=true  -> scripts/slurm/run_gpu_single.sh
# - use_gpu=false -> scripts/slurm/run_all_single.sh
# -------------------------------------------------------------------
BENCHMARKS=(
  "cybench/linear false"
  "cybench/rf false"
  "cybench/lstm false"
  "cybench/transformer false"
  "cybench/xgboost false"
  # "phenology/mean false"
  # "phenology/gdd false"
  # "phenology/rf false"
  # "phenology/lstm false"
  # "phenology/transformer false"
  # "phenology/xgboost false"
  # "breizhcrop/rf false"
  # "breizhcrop/lstm true"
  # "breizhcrop/transformer true"
  # "cropharvest/lstm false"
  # "cropharvest/transformer false"
  # "breizhcrop/cropfm false"
  # "cropharvest/cropfm false"
  # "cybench/cropfm false"
  # "phenology/cropfm false"
)

IFS=',' read -r -a seeds <<< "${BENCHMARK_SEEDS}"

echo "Submitting benchmark matrix..."
echo "Seeds: ${BENCHMARK_SEEDS}"
echo "Entries: ${#BENCHMARKS[@]}"

for entry in "${BENCHMARKS[@]}"; do
  read -r exp_name use_gpu <<< "${entry}"

  if [[ -z "${exp_name}" || -z "${use_gpu}" ]]; then
    echo "Skipping malformed entry: '${entry}'" >&2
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

  for seed in "${seeds[@]}"; do
    [[ -z "${seed}" ]] && continue
    echo "sbatch ${slurm_script} ${exp_name} ${seed} ${EXTRA_ARGS[*]:-}"
    sbatch "${slurm_script}" "${exp_name}" "${seed}" "${EXTRA_ARGS[@]}"
  done
done

echo "All benchmark jobs submitted."
