#!/usr/bin/env bash
# Run CropBench benchmark sweeps (5 seeds per experiment) from the repo root.
#
# Usage:
#   ./scripts/benchmark/run_benchmark_suite.sh cpu    # default CPU grid (cybench + phenology)
#   ./scripts/benchmark/run_benchmark_suite.sh gpu    # default GPU grid (breizhcrop)
#   ./scripts/benchmark/run_benchmark_suite.sh all    # gpu suite then cpu suite (sequential)
#
# Override experiments (for easier include/exclude in Slurm):
#   export EXPERIMENTS_LIST="cybench/linear,cybench/rf,phenology/cropfm"
#   ./scripts/benchmark/run_benchmark_suite.sh cpu   # mode ignored when EXPERIMENTS_LIST is set
#
# Environment:
#   BENCHMARK_SEEDS   Comma-separated seeds (default: 0,1,2,3,4)
#   EXTRA_ARGS        Extra Hydra overrides, e.g. 'trainer.max_epochs=20 log_level=WARNING'
#   CONDA_ENV         Conda env name (default: cropbench)
#
# Excludes: presto, presto_adapter, cropfm_adapter (per project convention).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODE="${1:-cpu}"
BENCHMARK_SEEDS="${BENCHMARK_SEEDS:-0,1,2,3,4}"
CONDA_ENV="${CONDA_ENV:-cropbench}"
EXPERIMENTS_LIST="${EXPERIMENTS_LIST:-}"

if [[ -n "${CONDA_PREFIX:-}" ]] && [[ -f "${CONDA_PREFIX}/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "${CONDA_PREFIX}/etc/profile.d/conda.sh"
elif command -v conda &>/dev/null; then
  eval "$(conda shell.bash hook)"
fi
if command -v conda &>/dev/null; then
  conda activate "${CONDA_ENV}"
fi

run_sweep () {
  local config_name="$1"
  echo "=========================================="
  echo "config_name=${config_name}"
  echo "seeds=${BENCHMARK_SEEDS}"
  echo "=========================================="
  IFS=',' read -r -a seeds <<< "${BENCHMARK_SEEDS}"
  for seed in "${seeds[@]}"; do
    [[ -z "${seed}" ]] && continue
    echo "---- run: +experiment=${config_name} seed=${seed} ----"
    # shellcheck disable=SC2086
    python -u train.py \
      +experiment="${config_name}" \
      seed="${seed}" \
      ${EXTRA_ARGS:-}
  done
}

# Run a single experiment key like "cybench/rf" or "breizhcrop/cropfm".
run_experiment_key () {
  local key="$1"
  local config_name="${key}"
  run_sweep "${config_name}"
}

# --- Breizhcrop (classification; GPU strongly recommended) ---
run_gpu_suite () {
  local exps=(breizhcrop/rf breizhcrop/cropfm)
  for e in "${exps[@]}"; do
    echo ">>> Breizhcrop: ${e##*/}"
    run_sweep "${e}"
  done
}

# --- CY-Bench (excludes presto*, cropfm_adapter) ---
run_cybench_suite () {
  local exps=(
    cybench/linear
    cybench/rf
    cybench/lstm
    cybench/transformer
    cybench/xgboost
    cybench/cropfm
  )
  for e in "${exps[@]}"; do
    echo ">>> CY-Bench: ${e##*/}"
    run_sweep "${e}"
  done
}

# --- Phenology (excludes presto*, cropfm_adapter) ---
run_phenology_suite () {
  local exps=(
    phenology/mean
    phenology/gdd
    phenology/rf
    phenology/lstm
    phenology/transformer
    phenology/xgboost
    phenology/cropfm
  )
  for e in "${exps[@]}"; do
    echo ">>> Phenology: ${e##*/}"
    run_sweep "${e}"
  done
}

run_cpu_suite () {
  run_cybench_suite
  run_phenology_suite
}

case "${MODE}" in
  gpu)
    if [[ -n "${EXPERIMENTS_LIST}" ]]; then
      IFS=',' read -r -a exp_keys <<< "${EXPERIMENTS_LIST}"
      for k in "${exp_keys[@]}"; do
        [[ -z "${k}" ]] && continue
        echo ">>> Experiment: ${k}"
        run_experiment_key "${k}"
      done
    else
      run_gpu_suite
    fi
    ;;
  cpu)
    if [[ -n "${EXPERIMENTS_LIST}" ]]; then
      IFS=',' read -r -a exp_keys <<< "${EXPERIMENTS_LIST}"
      for k in "${exp_keys[@]}"; do
        [[ -z "${k}" ]] && continue
        echo ">>> Experiment: ${k}"
        run_experiment_key "${k}"
      done
    else
      run_cpu_suite
    fi
    ;;
  all)
    if [[ -n "${EXPERIMENTS_LIST}" ]]; then
      IFS=',' read -r -a exp_keys <<< "${EXPERIMENTS_LIST}"
      for k in "${exp_keys[@]}"; do
        [[ -z "${k}" ]] && continue
        echo ">>> Experiment: ${k}"
        run_experiment_key "${k}"
      done
    else
      run_gpu_suite
      run_cpu_suite
    fi
    ;;
  *)
    echo "Usage: $0 {cpu|gpu|all}" >&2
    exit 1
    ;;
esac

echo "Done. Results: metrics.json under outputs/ or multirun/ (Hydra)."
echo "Aggregate: python scripts/benchmark/aggregate_multirun_metrics.py --root multirun"
