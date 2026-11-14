#!/bin/bash
# LIANet pretraining on a SLURM cluster (e.g. terrabyte), using the micromamba
# environment from env/setup_micromamba.sh. Submit from the repository root:
#
#   export LIANET_DATA=/path/to/LIANet_data LIANET_RESULTS=/path/to/results
#   sbatch env/slurm/pretrain.sbatch +experiment=paper_mr/burnscars_joint
#
# The job always runs with continue_run=auto: if it hits the time limit,
# submit the same command again (or use env/slurm/submit_chain.sh) and it
# continues from the last checkpoint. A finished run is not repeated.
#
# The global batch size (256) is fixed, so any number of GPUs reproduces the
# paper optimisation; fewer GPUs only take longer (gradient accumulation).
#
#SBATCH --job-name=lianet-pretrain
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=48:00:00
#SBATCH --output=%x-%j.out
## Site-specific settings, fill in for your cluster:
##SBATCH --partition=<gpu partition>
##SBATCH --account=<project>

set -euo pipefail
: "${LIANET_DATA:?Set LIANET_DATA to the data folder}"
: "${LIANET_RESULTS:?Set LIANET_RESULTS to the results folder}"
REPO="${LIANET_REPO:-$SLURM_SUBMIT_DIR}"

eval "$(micromamba shell hook --shell bash)"
micromamba activate "${LIANET_ENV:-lianet}"

# 16 loader workers per GPU in the paper setup; scale down to the CPUs available.
N_GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} / N_GPUS - 1 ))
WORKERS=$(( WORKERS > 16 ? 16 : WORKERS ))

cd "$REPO/Pretraining/src"
python main.py continue_run=auto \
    dataloader_train.num_workers="$WORKERS" dataloader_plot.num_workers=2 "$@"
