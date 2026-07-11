import os
import re
import subprocess
import sys
from pathlib import Path

# =====================================================================
# BENCHMARK CONFIGURATION
# =====================================================================
SEEDS = [32, 64, 128]

# Define exactly what runs for every dataset and every mode.
# This structure is explicit: you can override any model's GPU/args 
# directly in its block without affecting anything else.
CONFIG = {
    # ---------------------------------------------------------
    # "cybench_DE": {
    #     "all_features": {
    #         "feature_selection": False,
    #         "is_walkforward": True,
    #         "models": {
    #             "rf":          {"needs_gpu": False, "args": ""},
    #             # "transformer": {"needs_gpu": False, "args": ""},
    #             # "lstm":        {"needs_gpu": False, "args": ""},
    #         }
    #     },
    #     "cropfm_comparison": {
    #         "feature_selection": True,
    #         "is_walkforward": True,
    #         "models": {
    #             # "cropfm":      {"needs_gpu": False,  "args": "trainer.stage1.lr=1e-3 trainer.stage2.lr=1e-4 trainer.max_epochs=30 trainer.warmup_epochs=5 model.finetune_method=full"},
    #             "rf":          {"needs_gpu": False, "args": ""},
    #             # "transformer": {"needs_gpu": False, "args": ""},
    #             # "lstm":        {"needs_gpu": False, "args": ""},
    #         }
    #     }
    # },
    
    # "cybench_US": {
    #     "all_features": {
    #         "feature_selection": False,
    #         "is_walkforward": True,
    #         "models": {
    #             "rf":          {"needs_gpu": False, "args": "trainer.start_year=2019 trainer.end_year=2023"},
    #             # "transformer": {"needs_gpu": True, "args": "trainer.start_year=2019 trainer.end_year=2023"},
    #             # "lstm":        {"needs_gpu": True, "args": "trainer.start_year=2019 trainer.end_year=2023"},
    #         }
    #     },
    #     "cropfm_comparison": {
    #         "feature_selection": True,
    #         "is_walkforward": True,
    #         "models": {
    #             "cropfm":      {"needs_gpu": True,  "args": "trainer.start_year=2019 trainer.end_year=2023 trainer.stage1.lr=1e-3 trainer.stage2.lr=1e-4 trainer.max_epochs=30 trainer.warmup_epochs=5 model.finetune_method=full"},
    #             "rf":          {"needs_gpu": False, "args": "trainer.start_year=2019 trainer.end_year=2023"},
    #             # "transformer": {"needs_gpu": True, "args": "trainer.start_year=2019 trainer.end_year=2023"},
    #             # "lstm":        {"needs_gpu": True, "args": "trainer.start_year=2019 trainer.end_year=2023"},
    #         }
    #     }
    # },
    
    # "cybench_SN": {
    #     "all_features": {
    #         "feature_selection": False,
    #         "is_walkforward": True,
    #         "models": {
    #             "rf":          {"needs_gpu": False, "args": "trainer.start_year=2011 trainer.end_year=2015"},
    #             # "transformer": {"needs_gpu": False, "args": "trainer.start_year=2011 trainer.end_year=2015"},
    #             # "lstm":        {"needs_gpu": False, "args": "trainer.start_year=2011 trainer.end_year=2015"},
    #         }
    #     },
    #     "cropfm_comparison": {
    #         "feature_selection": True,
    #         "is_walkforward": True,
    #         "models": {
    #             # "cropfm":      {"needs_gpu": False,  "args": "trainer.start_year=2011 trainer.end_year=2015 trainer.stage1.lr=1e-3 trainer.stage2.lr=1e-4 trainer.max_epochs=30 trainer.warmup_epochs=5 model.finetune_method=full"},
    #             "rf":          {"needs_gpu": False, "args": "trainer.start_year=2011 trainer.end_year=2015"},
    #             # "transformer": {"needs_gpu": False, "args": "trainer.start_year=2011 trainer.end_year=2015"},
    #             # "lstm":        {"needs_gpu": False, "args": "trainer.start_year=2011 trainer.end_year=2015"},
    #         }
    #     }
    # },
    
    # # ---------------------------------------------------------
    # "phenology": {
    #     "all_features": {
    #         "feature_selection": False,
    #         "is_walkforward": False,
    #         "models": {
    #             # "rf":          {"needs_gpu": False, "args": "model.max_samples=null"},
    #             # "transformer": {"needs_gpu": False, "args": ""},
    #             # "lstm":        {"needs_gpu": False, "args": ""},
    #             # "gdd":         {"needs_gpu": False, "args": ""},
    #             "cropfm":      {"needs_gpu": False, "args": "model.finetune_method=rf model.rf_max_samples=null"},
    #             # "cropfm":      {"needs_gpu": True, "args": "trainer.stage1.lr=1e-3 trainer.stage2.lr=1e-4 trainer.max_epochs=30 trainer.warmup_epochs=5 model.finetune_method=full"},
    #         }
    #     }
    # },
    
    # # # ---------------------------------------------------------
    "breizhcrop": {
        "all_features": {
            "feature_selection": False,
            "is_walkforward": False,
            "models": {
                # BreizhCrop dataset requires GPUs for everything
                "rf":          {"needs_gpu": False, "args": "model.max_samples=null"}, 
                # "transformer": {"needs_gpu": True,  "args": ""},
                # "lstm":        {"needs_gpu": True,  "args": ""},
                # "cropfm":      {"needs_gpu": False,  "args": "model.finetune_method=rf"},
                # "cropfm":      {"needs_gpu": True,  "args": "trainer.stage1.lr=1e-3 trainer.stage2.lr=1e-4 trainer.max_epochs=30 trainer.warmup_epochs=5 model.finetune_method=full"},
            }
        }
    },
    
    # ---------------------------------------------------------
    # "cropharvest": {
    # #     "all_features": {
    # #         "feature_selection": False,
    # #         "is_walkforward": False,
    # #         "models": {
    # #             "rf":          {"needs_gpu": False, "args": ""},
    # #             "transformer": {"needs_gpu": False,  "args": ""},
    # #             "lstm":        {"needs_gpu": False,  "args": ""},
    # #         }
    # #     },
    #     "cropfm_comparison": {
    #         "feature_selection": True,
    #         "is_walkforward": False,
    #         "models": {
    #             "cropfm":      {"needs_gpu": False,  "args": "model.finetune_method=full"},
    #             # "rf":          {"needs_gpu": False, "args": ""},
    #             # "transformer": {"needs_gpu": False,  "args": ""},
    #             # "lstm":        {"needs_gpu": False,  "args": ""},
    #         }
    #     }
    # }
    "yieldsat": {
        "all_features": {
            "feature_selection": False,
            "is_walkforward": False,
            "models": {
                "rf":          {"needs_gpu": False, "args": "model.max_samples=null"},
                # "transformer": {"needs_gpu": True,  "args": ""},
                # "lstm":        {"needs_gpu": True,  "args": ""},
            }
        },

        # "cropfm_comparison": {
        #     "feature_selection": True,
        #     "is_walkforward": False,
        #     "models": {
                # "rf":          {"needs_gpu": False, "args": "model.max_samples=null"},
                # "transformer": {"needs_gpu": True,  "args": ""},
                # "lstm":        {"needs_gpu": True,  "args": ""},
                # "cropfm_rf":   {"needs_gpu": False, "args": "model.finetune_method=rf model.rf_max_samples=null"},
                # "cropfm_full": {"needs_gpu": True,  "args": "batch_size=512 model.finetune_method=full trainer.stage2.lr=1e-4 trainer.warmup_epochs=5 trainer.max_epochs=30"},
            # }
        # }
    }
}

# =====================================================================
# SCRIPT LOGIC (Do not edit below)
# =====================================================================

ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
os.chdir(ROOT_DIR)

TASKS_DIR = ROOT_DIR / "outputs" / "tasks"
TASKS_DIR.mkdir(parents=True, exist_ok=True)

CPU_TASK_FILE = TASKS_DIR / "benchmark_cpu.txt"
GPU_TASK_FILE = TASKS_DIR / "benchmark_gpu.txt"

cpu_commands = []
gpu_commands = []

for config_key, modes in CONFIG.items():
    dataset_folder = config_key
    dataset_args = ""
    
    if config_key.startswith("cybench_"):
        region = config_key.split("_")[1]
        dataset_folder = "cybench"
        dataset_args = f"dataset.dataset_name=maize_{region}"
    elif config_key == "cybench":
        dataset_folder = "cybench"

    for mode_name, mode_cfg in modes.items():
        is_wf = mode_cfg.get("is_walkforward", False)
        use_fs = mode_cfg.get("feature_selection", False)
        
        fs_arg = f"preprocessing.feature_selection.use_feature_selection={'true' if use_fs else 'false'}"
        
        for model, model_cfg in mode_cfg["models"].items():
            needs_gpu = model_cfg["needs_gpu"]
            
            for seed in SEEDS:
                # Base arguments
                # 'cropfm_rf' and 'cropfm_full' are distinct dict keys to avoid
                # Python silently dropping duplicate 'cropfm' keys, but they both
                # resolve to the same experiment config file (cropfm.yaml).
                experiment_model = model.split("_")[0] if model.startswith("cropfm_") else model
                args = [
                    f"+experiment={dataset_folder}/{experiment_model}",
                    f"seed={seed}",
                    fs_arg
                ]
                
                if dataset_args:
                    args.append(dataset_args)
                
                # Model-specific arguments
                if model_cfg.get("args"):
                    args.append(model_cfg["args"])
                    
                # Walk-forward arguments
                if is_wf:
                    args.append("trainer=walk_forward")
                    if model.startswith("cropfm"):
                        args.append("trainer.wrapped_trainer_type=lightning_fm")
                    elif model in ["lstm", "transformer"]:
                        args.append("trainer.wrapped_trainer_type=lightning_nn")
                    else:
                        args.append("trainer.wrapped_trainer_type=naive")
                
                # Output directory
                # For cropfm, insert the finetune_method (e.g. 'full', 'rf') as an
                # extra level so runs are grouped by finetuning strategy:
                #   outputs/exp-<dataset>/cropfm/<mode>/<finetune_method>/<seed>
                # For all other models the layout stays flat:
                #   outputs/exp-<dataset>/<model>/<mode>/<seed>
                ft_match = re.search(r"model\.finetune_method=(\S+)", model_cfg.get("args", ""))
                if ft_match:
                    run_dir = f"outputs/exp-{config_key}/{experiment_model}/{mode_name}/{ft_match.group(1)}/{seed}"
                else:
                    run_dir = f"outputs/exp-{config_key}/{experiment_model}/{mode_name}/{seed}"
                args.append(f"hydra.run.dir={run_dir}")
                
                cmd_str = " ".join(args)
                if needs_gpu:
                    gpu_commands.append(cmd_str)
                else:
                    cpu_commands.append(cmd_str)

# Write to task files
with open(CPU_TASK_FILE, "w") as f:
    if cpu_commands:
        f.write("\n".join(cpu_commands) + "\n")

with open(GPU_TASK_FILE, "w") as f:
    if gpu_commands:
        f.write("\n".join(gpu_commands) + "\n")

print(f"Generated {len(cpu_commands)} CPU tasks and {len(gpu_commands)} GPU tasks.")

# Stop before submitting if --dry-run is passed
if "--dry-run" in sys.argv:
    print("\n--- DRY RUN: No jobs submitted. View task files in outputs/tasks/ ---")
    sys.exit(0)

# Submit arrays
def submit_array(task_file, slurm_script, task_count):
    if task_count == 0:
        return
    max_idx = task_count - 1
    cmd = ["sbatch", f"--array=0-{max_idx}", slurm_script, str(task_file)]
    print(f"Submitting: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

submit_array(CPU_TASK_FILE, "scripts/slurm/run_cpu_array.sh", len(cpu_commands))
submit_array(GPU_TASK_FILE, "scripts/slurm/run_gpu_array.sh", len(gpu_commands))
