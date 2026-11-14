#!/bin/bash
# Run one line of a fine-tuning job file per array task (one GPU each):
#
#   python experiments/paper_mr/finetune_jobs.py > jobs.txt
#   sbatch --array=1-$(wc -l < jobs.txt)%16 env/slurm/finetune_array.sbatch jobs.txt
#
#SBATCH --job-name=lianet-finetune
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=%x-%A_%a.out
## Site-specific settings, fill in for your cluster:
##SBATCH --partition=<gpu partition>
##SBATCH --account=<project>

set -euo pipefail
set -f  # job arguments contain [..]; never glob-expand them
: "${LIANET_DATA:?Set LIANET_DATA}"
: "${LIANET_RESULTS:?Set LIANET_RESULTS}"
REPO="${LIANET_REPO:-$SLURM_SUBMIT_DIR}"
ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")

eval "$(micromamba shell hook --shell bash)"
micromamba activate "${LIANET_ENV:-lianet}"
cd "$REPO/Finetuning/src"
python finetune.py num_workers="${SLURM_CPUS_PER_TASK:-8}" $ARGS
