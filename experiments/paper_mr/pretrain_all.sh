#!/usr/bin/env bash
# Reproduce all LIANet-MR pretraining runs, in dependency order.
#
#   export LIANET_DATA=/path/to/LIANet_data LIANET_RESULTS=/path/to/results
#   bash experiments/paper_mr/pretrain_all.sh
#
# Each run takes several days on 8 GPUs; on a SLURM cluster submit the lines
# below individually with env/slurm/pretrain.sbatch instead. Runs that have
# already finished are skipped (continue_run=auto), so this script can be
# restarted after an interruption.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../Pretraining/src"
run() { python main.py continue_run=auto "$@"; }

# Joint pretraining (Tables 1-3)
run +experiment=paper_mr/pastis_joint
run +experiment=paper_mr/burnscars_joint

# Sequential pretraining (Table 2, Fig. 5): stage 1, then stage 2 in both orders
run +experiment=paper_mr/burnscars_single tile=T11SMT
run +experiment=paper_mr/burnscars_single tile=T16REV
run +experiment=paper_mr/burnscars_sequential first_tile=T11SMT second_tile=T16REV nEpochs=300
run +experiment=paper_mr/burnscars_sequential first_tile=T16REV second_tile=T11SMT nEpochs=400

# Single-region PASTIS models
for tile in T31TFJ T32ULU T31TFM T30UXV; do
    run +experiment=paper_mr/pastis_single tile="$tile"
done
