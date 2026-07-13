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
# All runs set needs_gpu: True and pass GPU/override parameters
CONFIG = {
    # ---------------------------------------------------------
    # "cybench_DE": {
    #     "all_features": {
    #         "is_walkforward": True,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false"},
    #         }
    #     },
    #     "cropfm_comparison": {
    #         "is_walkforward": True,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false"},
    #         }
    #     }
    # },
    # "cybench_US": {
    #     "all_features": {
    #         "is_walkforward": True,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false trainer.start_year=2019 trainer.end_year=2023"},
    #         }
    #     },
    #     "cropfm_comparison": {
    #         "is_walkforward": True,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false trainer.start_year=2019 trainer.end_year=2023"},
    #         }
    #     }
    # },
    # "cybench_SN": {
    #     "all_features": {
    #         "is_walkforward": True,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false trainer.start_year=2011 trainer.end_year=2015"},
    #         }
    #     },
    #     "cropfm_comparison": {
    #         "is_walkforward": True,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false trainer.start_year=2011 trainer.end_year=2015"},
    #         }
    #     }
    # },
    # # ---------------------------------------------------------
    # "phenology": {
    #     "all_features": {
    #         "is_walkforward": False,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false"},
    #         }
    #     },
    #     "cropfm_comparison": {
    #         "is_walkforward": False,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false"},
    #         }
    #     }
    # },
    # # ---------------------------------------------------------
    # "breizhcrop": {
    #     "all_features": {
    #         "is_walkforward": False,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false"},
    #         }
    #     },
    #     "cropfm_comparison": {
    #         "is_walkforward": False,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false"},
    #         }
    #     }
    # },
    # # ---------------------------------------------------------
    # "cropharvest": {
    #     "all_features": {
    #         "is_walkforward": False,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false"},
    #         }
    #     },
    #     "cropfm_comparison": {
    #         "is_walkforward": False,
    #         "models": {
    #             "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false"},
    #         }
    #     }
    # },
    # ---------------------------------------------------------
    "yieldsat": {
        "all_features": {
            "is_walkforward": False,
            "models": {
                "tabpfn": {"needs_gpu": True, "args": "model.device=cuda preprocessing.feature_selection.use_feature_selection=false subsample.train=50000 subsample.val=10000 subsample.test=20000"},
            }
        }
    }
}

# =====================================================================
# SCRIPT LOGIC
# =====================================================================

ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
os.chdir(ROOT_DIR)

TASKS_DIR = ROOT_DIR / "outputs" / "tasks"
TASKS_DIR.mkdir(parents=True, exist_ok=True)

CPU_TASK_FILE = TASKS_DIR / "tabpfn_cpu.txt"
GPU_TASK_FILE = TASKS_DIR / "tabpfn_gpu.txt"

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
        
        for model, model_cfg in mode_cfg["models"].items():
            needs_gpu = model_cfg["needs_gpu"]
            
            for seed in SEEDS:
                args = [
                    f"+experiment={dataset_folder}/{model}",
                    f"seed={seed}"
                ]
                
                if dataset_args:
                    args.append(dataset_args)
                
                # Model-specific arguments
                if model_cfg.get("args"):
                    args.append(model_cfg["args"])
                    
                # Walk-forward trainer wrapper setup
                if is_wf:
                    args.append("trainer=walk_forward")
                    args.append("trainer.wrapped_trainer_type=naive")
                
                # Output directory layout
                run_dir = f"outputs/exp-{config_key}/{model}/{mode_name}/{seed}"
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
    print(f"\n--- DRY RUN: No jobs submitted. View tasks in {CPU_TASK_FILE} and {GPU_TASK_FILE} ---")
    sys.exit(0)

# Submit Slurm array
def submit_array(task_file, slurm_script, task_count):
    if task_count == 0:
        return
    max_idx = task_count - 1
    cmd = ["sbatch", f"--array=0-{max_idx}", slurm_script, str(task_file)]
    print(f"Submitting: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

submit_array(CPU_TASK_FILE, "scripts/slurm/run_cpu_array.sh", len(cpu_commands))
submit_array(GPU_TASK_FILE, "scripts/slurm/run_gpu_array.sh", len(gpu_commands))
