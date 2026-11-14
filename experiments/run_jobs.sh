#!/usr/bin/env bash
# Run a job file (one finetune.py argument list per line) on local GPUs, one
# job per GPU at a time. Finished runs are skipped, so it can be restarted.
#
#   GPUS="0 1 2 3" bash experiments/run_jobs.sh jobs.txt
set -uo pipefail
set -f  # job arguments contain [..]; never glob-expand them
JOBS="$(realpath "$1")"
GPUS=(${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')})
cd "$(dirname "${BASH_SOURCE[0]}")/../Finetuning/src"
LOGS="${LOGS:-$PWD/job_logs}"; mkdir -p "$LOGS"
for i in "${!GPUS[@]}"; do
    (
        n=0
        while IFS= read -r args; do
            [ -z "$args" ] && continue
            if (( n % ${#GPUS[@]} == i )); then
                CUDA_VISIBLE_DEVICES=${GPUS[$i]} python finetune.py $args > "$LOGS/job_$n.log" 2>&1 \
                    || echo "FAILED (see $LOGS/job_$n.log): $args"
            fi
            n=$((n + 1))
        done < "$JOBS"
    ) &
done
wait
