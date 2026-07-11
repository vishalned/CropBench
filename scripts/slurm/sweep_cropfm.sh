#!/bin/bash
#SBATCH --job-name=cropfm_sweep
#SBATCH --output=/gpfs/home2/vnedungadi/CropBench/slurm_logs/cropfm_sweep_%A_%a.out
#SBATCH --error=/gpfs/home2/vnedungadi/CropBench/slurm_logs/cropfm_sweep_%A_%a.err
#SBATCH --mem=16G
#SBATCH --partition=rome
#SBATCH --time=05:00:00
#SBATCH --array=0-11
#SBATCH --cpus-per-task=4

echo "Job started at: $(date)"
start_ts=$(date +%s)

source ~/.bashrc
conda activate cropbench

cd /gpfs/home2/vnedungadi/CropBench

set -euo pipefail

# Define hyperparameter arrays
LEARNING_RATES=(5e-4 1e-4 5e-5)
EPOCHS=(30 50)
WARMUP_EPOCHS=(0 5)

num_lr=${#LEARNING_RATES[@]}
num_ep=${#EPOCHS[@]}
num_warmup=${#WARMUP_EPOCHS[@]}

lr_idx=$(( SLURM_ARRAY_TASK_ID / (num_ep * num_warmup) ))
rem=$(( SLURM_ARRAY_TASK_ID % (num_ep * num_warmup) ))
ep_idx=$(( rem / num_warmup ))
warmup_idx=$(( rem % num_warmup ))

lr=${LEARNING_RATES[$lr_idx]}
ep=${EPOCHS[$ep_idx]}
warmup=${WARMUP_EPOCHS[$warmup_idx]}

if [ "$lr" == "5e-4" ]; then stage1_lr="5e-3"
elif [ "$lr" == "1e-4" ]; then stage1_lr="1e-3"
elif [ "$lr" == "5e-5" ]; then stage1_lr="5e-4"
else stage1_lr="1e-4"; fi

echo "=========================================================="
echo "Task ID: $SLURM_ARRAY_TASK_ID"
echo "Running -> LR (stage2): $lr | Epochs: $ep | Warmup: $warmup"
echo "=========================================================="

python train.py \
    +experiment=cybench/cropfm \
    model.finetune_method=full \
    dataset.dataset_name=maize_DE \
    trainer.max_epochs=$ep \
    trainer.warmup_epochs=$warmup \
    trainer.stage1.lr=$stage1_lr \
    trainer.stage2.lr=$lr \
    hydra.run.dir=outputs/sweep_maize_DE_lr${lr}_ep${ep}_warmup${warmup}

echo "Job finished at: $(date)"
end_ts=$(date +%s)
elapsed=$(( end_ts - start_ts ))
echo "Job runtime: ${elapsed} seconds (~$((elapsed/60)) minutes)"
