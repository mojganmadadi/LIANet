#!/usr/bin/env bash
# Submit N chained pretraining jobs; each starts when the previous one ends and
# continues the same run (continue_run=auto). Jobs after completion exit at once.
#
#   env/slurm/submit_chain.sh 4 +experiment=paper_mr/pastis_joint
set -euo pipefail
N="$1"; shift
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB=$(sbatch --parsable "$DIR/pretrain.sbatch" "$@")
echo "submitted $JOB"
for _ in $(seq 2 "$N"); do
    JOB=$(sbatch --parsable --dependency=afterany:"$JOB" "$DIR/pretrain.sbatch" "$@")
    echo "submitted $JOB (after previous)"
done
