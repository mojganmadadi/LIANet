#!/usr/bin/env bash
# Create the LIANet environment with micromamba (no root or Docker needed;
# suitable for HPC systems such as terrabyte):
#
#   bash env/setup_micromamba.sh            # creates env "lianet"
#   micromamba activate lianet
set -euo pipefail
ENV_NAME="${1:-lianet}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

micromamba create -y -n "$ENV_NAME" -c conda-forge python=3.10.14 pip
micromamba run -n "$ENV_NAME" pip install --no-cache-dir \
    torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118
micromamba run -n "$ENV_NAME" pip install --no-cache-dir -r "$HERE/requirements.txt"
micromamba run -n "$ENV_NAME" python -c \
    "import torch, rasterio, hydra; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU available:', torch.cuda.is_available())"
