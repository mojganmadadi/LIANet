# Pretraining

LIANet learns a continuous representation of a Sentinel-2 archive by
reconstructing image patches from their coordinates and acquisition date.
Each **region** (one Sentinel-2 tile, or two horizontally adjacent tiles) has
its own multi-resolution hash table; the CNN decoder and the temporal encoder
are shared by all regions.

Three pretraining setups are supported:

| Setup | What is trained | Config |
|---|---|---|
| Single-region | one hash table + decoder | `paper_mr/*_single`, `examples/single_region` |
| Joint (LIANet-MR) | N hash tables + one shared decoder, all at once | `paper_mr/*_joint`, `examples/joint` |
| Sequential (LIANet-MR) | a new hash table added to a pretrained model; decoder, time encoder and old tables frozen | `paper_mr/burnscars_sequential`, `examples/sequential` |

## Running

From `Pretraining/src`, with the environment set up (see the main README):

```bash
export LIANET_DATA=/path/to/LIANet_data        # contains <TILE>/<YYYYMMDDTHHMMSS>.tif
export LIANET_RESULTS=/path/to/LIANet_results
python main.py +experiment=paper_mr/burnscars_joint
```

All options live in [`src/configs/pretrain.yaml`](src/configs/pretrain.yaml) and
can be overridden on the command line (Hydra syntax), for example
`nEpochs=100` or `gpus=[0,1]`.

Each run writes to `$LIANET_RESULTS/pretraining/<experimentname>/<timestamp>/`:

```
used_parameters.json      resolved configuration (fine-tuning rebuilds the model from it)
run_info.json             git commit, GPUs, batch/accumulation, torch/CUDA versions
model_checkpoints/
  latest_validation_checkpoint.pt    weights after the last finished epoch (used by fine-tuning)
  checkpoint_Epoch<E>_Iteration<S>.pt
logs/                     TensorBoard
TRAINING_COMPLETE         written when the run has finished
```

`$LIANET_RESULTS/pretraining/<experimentname>/latest` points to the most recent run.

### GPUs and batch size

`gpus: null` (default) uses every visible GPU, so `CUDA_VISIBLE_DEVICES` and
SLURM allocations are respected. The optimisation is defined by
`global_batch_size: 256`; with fewer than 8 GPUs, gradients are accumulated
(`256 / (32 x n_gpus)` steps), so the paper runs can be reproduced on any
number of GPUs. Only the run time changes.

### Interrupted runs

Add `continue_run=auto` to continue the latest run of an experiment from its
last checkpoint (model, optimizer, LR schedule and AMP scaler are restored).
The configuration must be identical; a finished run is not repeated. The
SLURM template (`env/slurm/pretrain.sbatch`) always does this.

## Reproducing the LIANet-MR paper models

All paper runs share the hyperparameters in `pretrain.yaml` (13 levels,
T = 2^19, F = 128, AdamW lr 5e-4 with 5 warm-up epochs and cosine decay, L1
loss, global batch 256, 1,024,000 patches of 128 x 128 per epoch, seed 44)
and differ only in regions and schedule:

| Paper use | Command | Epochs |
|---|---|---|
| PASTIS, Tables 1 and 3 (joint) | `python main.py +experiment=paper_mr/pastis_joint` | 854 of a 1600-epoch schedule |
| BurnScars, Tables 1 and 2 (joint) | `python main.py +experiment=paper_mr/burnscars_joint` | 800 |
| BurnScars sequential, stage 1 | `python main.py +experiment=paper_mr/burnscars_single tile=T11SMT` (and `tile=T16REV`) | 400 |
| BurnScars sequential S→T / T→S, stage 2 (Table 2, Fig. 5) | `python main.py +experiment=paper_mr/burnscars_sequential first_tile=T11SMT second_tile=T16REV nEpochs=300`<br>`python main.py +experiment=paper_mr/burnscars_sequential first_tile=T16REV second_tile=T11SMT nEpochs=400` | 300 / 400 |
| PASTIS single-region models | `python main.py +experiment=paper_mr/pastis_single tile=<T31TFJ\|T32ULU\|T31TFM\|T30UXV>` | 300 |

[`experiments/paper_mr/pretrain_all.sh`](../experiments/paper_mr/pretrain_all.sh)
runs them all in dependency order.

On 8 x H100 the paper runs took about 14-16 h per 100 epochs (35 h per 100
epochs for the sequential stage), so a full run takes several days.

**Determinism.** Seeds are fixed per process, but hash-table gathers and their
gradients use non-deterministic CUDA kernels and mixed precision, so re-runs
match the paper models statistically, not bit for bit.

## Sequential pretraining

See [`SEQUENTIAL_PRETRAINING.md`](src/SEQUENTIAL_PRETRAINING.md).
