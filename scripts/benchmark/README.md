# Benchmark sweeps

## What runs

- **CPU suite** (`run_benchmark_suite.sh cpu`): CY-Bench + Phenology experiments, **excluding** `presto`, `presto_adapter`, `cropfm_adapter`.
- **GPU suite** (`run_benchmark_suite.sh gpu`): Breizhcrop `rf` and `cropfm` (classification; GPU strongly recommended).

Seeds default to `0,1,2,3,4` (override with `BENCHMARK_SEEDS`).

## Commands

From the **repository root**:

```bash
chmod +x scripts/benchmark/run_benchmark_suite.sh

# Local / interactive
./scripts/benchmark/run_benchmark_suite.sh cpu
./scripts/benchmark/run_benchmark_suite.sh gpu

# Optional overrides (examples)
export EXTRA_ARGS="log_level=WARNING"
export BENCHMARK_SEEDS="0,1,2,3,4"
./scripts/benchmark/run_benchmark_suite.sh cpu
```

Slurm (edit `cd` paths and partitions for your cluster):

```bash
sbatch scripts/slurm/run_benchmark_gpu.sh
sbatch scripts/slurm/run_benchmark_cpu.sh
```

## Collect results

Each run writes `metrics.json` in the Hydra output directory (under `multirun/` or `outputs/`).

```bash
python scripts/benchmark/aggregate_multirun_metrics.py --out-dir analysis/benchmark_results
python scripts/benchmark/aggregate_multirun_metrics.py --root multirun --root outputs --plot
```

Outputs:

- `all_runs.csv` / `all_runs.md` — one row per `metrics.json`
- `summary_by_dataset_model.csv` / `.md` — mean ± std over seeds per (dataset, model, trainer)

## Faster iteration (optional)

- `export EXTRA_ARGS="trainer.max_epochs=15"` — shorter FM/NN training (tune per model).
- `export BENCHMARK_SEEDS="42"` — single seed smoke test.
- Keep `preprocessing.normalize.force_recompute=false` (default) so stats are reused.
- Increase `batch_size` if GPU memory allows (CY-Bench / FM).
- Run **gpu** and **cpu** suites as **separate jobs** so Breizhcrop does not block the long CPU grid.
