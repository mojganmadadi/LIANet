# Fine-tuning: cross-region transfer

A pretrained LIANet(-MR) is adapted to a downstream task with labels from one
or more **source** regions and evaluated on **target** regions whose labels
are never used. The hash tables, time encoder and decoder trunk stay frozen;
only a new convolutional head (0.80 M parameters) is trained. Because all
regions of a LIANet-MR model share the decoder, the head trained on the
source regions can be applied to the target regions' hash tables directly.

```bash
cd Finetuning/src
python finetune.py task=burnscars model=lianet \
    pretrained=$LIANET_RESULTS/pretraining/burnscars_joint_2regions/latest \
    'source_regions=[T11SMT]' 'target_regions=[T16REV]' seed=42
```

Options are in [`src/configs/finetune.yaml`](src/configs/finetune.yaml); task
definitions and their default hyperparameters per model in
[`src/configs/task/`](src/configs/task).

| Task (`task=`) | Labels | Tiles | Metric |
|---|---|---|---|
| `pastis` | PASTIS crop types, 19 classes (void ignored) | T31TFJ, T32ULU, T31TFM, T30UXV | macro IoU / precision / F1 |
| `burnscars` | HLS BurnScars, binary | T11SMT, T16REV | macro IoU / precision / F1 |
| `buildings_binary` | Microsoft building footprints at 2.5 m (4x super-resolution) | T31TFM, T32ULU | macro IoU / precision / F1 |
| `buildings_density` | building fraction per 10 m pixel | T31TFM, T32ULU | MAE / MSE |

Models (`model=`): `lianet` (needs `pretrained=<pretraining run dir>`; the
regions must be part of that model), and the baselines `unet` and
`micro_unet`, trained from scratch on the Sentinel-2 patches.

## Evaluation protocol

The same protocol is used for every task, model and number of source regions:

1. Train on the **training split of the source regions** for a fixed number of
   epochs (task defaults in `configs/task/*.yaml`).
2. Keep the **final** model. No checkpoint or hyperparameter is selected on
   target data; the source validation split is only logged.
3. Evaluate on the **held-out split of each target region**:
   * BurnScars: the validation acquisitions of the target tile;
   * buildings: the 20 % held-out patch locations of the target tile
     (`scripts/make_building_splits.py`);
   * PASTIS: fold `val_fold` of the target tile. The same fold is excluded
     from training in the source tiles, so with `val_fold=k` training uses
     folds != k and evaluation uses fold k.
4. Average over seeds (42, 111, 222, 333, 444), source/target pairs and, for
   PASTIS, the five folds.

Each run writes `$LIANET_RESULTS/finetuning/<task>/<model>/<sources>_to_<targets>/[fold<k>/]seed<s>/`
with `config.yaml`, `last.pt` (for LIANet only the trained head), TensorBoard
logs and `results.json` (target metrics). Runs with `results.json` are skipped,
so interrupted job lists can simply be restarted.

## Reproducing the paper tables

```bash
python experiments/paper_mr/finetune_jobs.py --tables 1 2 3 > jobs.txt   # 1410 runs
GPUS="0 1 2 3" bash experiments/run_jobs.sh jobs.txt                     # local GPUs
# or on SLURM: sbatch --array=1-$(wc -l < jobs.txt)%16 env/slurm/finetune_array.sbatch jobs.txt
python Finetuning/src/summarize.py --csv all_runs.csv
```

| Table | Runs |
|---|---|
| 1 | every task, LIANet-MR (`pastis_joint_4regions` for PASTIS and buildings, `burnscars_joint_2regions` for BurnScars), UNet and Micro-UNet; one source region |
| 2 | BurnScars with the two sequentially pretrained models |
| 3 | PASTIS with two and three source regions |

The pretrained models must exist first (see [Pretraining/README.md](../Pretraining/README.md)).
