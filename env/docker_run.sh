#!/usr/bin/env bash
# Build the LIANet image and open a shell in it with the repository, data and
# results folders mounted:
#
#   LIANET_DATA=/path/to/LIANet_data LIANET_RESULTS=/path/to/results env/docker_run.sh
#
# Inside the container the repository is at /home/user/LIANet, the data at
# /home/user/data and the results at /home/user/results.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${LIANET_DATA:-$HOME/Data/LIANet_data}"
RESULTS="${LIANET_RESULTS:-$HOME/Results/LIANet_results}"
IMAGE="${LIANET_IMAGE:-lianet:v5}"
mkdir -p "$RESULTS"

docker build -t "$IMAGE" --build-arg HOST_UID="$(id -u)" --build-arg HOST_GID="$(id -g)" \
    -f "$REPO/env/Dockerfile" "$REPO/env"

docker run -it --rm --gpus all --ipc=host --shm-size 48G \
    -v "$REPO":/home/user/LIANet \
    -v "$DATA":/home/user/data \
    -v "$RESULTS":/home/user/results \
    "$IMAGE" "$@"
