# Baselines: geospatial foundation models and embedding products

Cross-region baselines of the LIANet-MR paper:

- **TerraMind-base** and **Prithvi-EO-2.0-300M** via [TerraTorch](https://github.com/IBM/terratorch),
  each with full fine-tuning, a frozen encoder, and embedding-based adaptation;
- **AlphaEarth** and **TESSERA** annual embeddings with a lightweight convolutional decoder.

> **Note:** this folder is a snapshot of the code used for the paper's baseline runs.
> It is self-contained and still uses the pre-`v5.0.0` fine-tuning structure
> (`train.py`, `settings.py`), so it is **not yet compatible** with the `v5.0.0`
> fine-tuning code in `Finetuning/`. Paths, the environment and the task
> definitions may need adapting before the runs can be repeated.

## Contents

```
src/                    fine-tuning code with the TerraTorch / embedding models
  configs/              one config per task, model and adaptation mode
  models/terratorch_models/
  run_cross_region_experiment.py   train on source regions, evaluate on target regions
get_embeddings/         download AlphaEarth / TESSERA embeddings and build the lookup manifests
docker/                 environment (adds `terratorch`; the version used for the paper was not pinned)
```

Data and output locations default to `/home/user/lianet_bench`; set
`LIANET_DATA_DIR` (configs) or `DATA_ROOT` (scripts) to your own folder.
The `*_lsf.sh` scripts are job scripts for an LSF cluster.
