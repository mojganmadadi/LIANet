# 🛰️ LIANet: Location Is All You Need

Continuous spatiotemporal neural representations of Earth observation data.
LIANet represents a local Sentinel-2 archive as a function of location and
time (multi-resolution hash tables + a CNN decoder). Once pretrained by image
reconstruction, it can be fine-tuned for dense downstream tasks with a small
number of trainable parameters.

This repository contains the code for two papers:

| Paper | Code |
|---|---|
| **LIANet** — *Location Is All You Need: Continuous Spatiotemporal Neural Representations of Earth Observation Data*, CVPR 2026 Workshops (EarthVision). [Paper (CVF)](https://openaccess.thecvf.com/content/CVPR2026W/EarthVision/html/Madadikhaljan_Location_Is_All_You_Need_Continuous_Spatiotemporal_Neural_Representations_of_CVPRW_2026_paper.html) · [arXiv:2604.07092](https://arxiv.org/abs/2604.07092) | tag [`v1.0.1`](../../tree/v1.0.1) |
| **LIANet-MR** — *Multi-Region Continuous Spatiotemporal Neural Representations for Cross-Region Adaptation in Earth Observation* (under review) | this version (`v5.x`) |

LIANet-MR represents several regions at once: each region has its own hash
tables and all regions share one decoder. A decoder fine-tuned with labels
from source regions can then predict in unlabeled target regions. The
regions are pretrained **jointly** or **sequentially**; single-region
pretraining (the original LIANet) is the special case of one region.

## Repository layout

```
lianet/                LIANet model, shared by pretraining and fine-tuning
Pretraining/           reconstruction pretraining (single-region, joint, sequential)
Finetuning/            cross-region fine-tuning and evaluation
baselines/             foundation-model and embedding baselines (snapshot, see its README)
scripts/               download of data and checkpoints from Hugging Face
env/                   Dockerfile, pinned requirements, micromamba setup, SLURM templates
experiments/           scripts that reproduce the LIANet-MR paper runs
```

## Setup

Two equivalent environments are provided, both with Python 3.10, PyTorch 2.3.0
and CUDA 11.8 and the package versions used for the paper
([`env/requirements.txt`](env/requirements.txt)).

**Docker** (workstations):

```bash
LIANET_DATA=/path/to/LIANet_data LIANET_RESULTS=/path/to/results env/docker_run.sh
```

This builds the image and opens a shell with the repository at
`/home/user/LIANet`, the data at `/home/user/data` and results at
`/home/user/results`.

**micromamba** (HPC clusters without Docker, e.g. terrabyte):

```bash
bash env/setup_micromamba.sh        # creates the environment "lianet"
micromamba activate lianet
export LIANET_DATA=/path/to/LIANet_data LIANET_RESULTS=/path/to/results
```

On SLURM clusters, submit with [`env/slurm/pretrain.sbatch`](env/slurm/pretrain.sbatch)
(fill in partition and account). Long runs continue automatically across jobs,
see [`env/slurm/submit_chain.sh`](env/slurm/submit_chain.sh).

## Data and checkpoints

Data and models are on Hugging Face; each code version has a matching tag:

| | Data | Checkpoints |
|---|---|---|
| `v5.x` (LIANet-MR) | [LIANet-dataset @ v5.0.0](https://huggingface.co/datasets/MojganMadadikhaljan/LIANet-dataset/tree/v5.0.0) | [LIANet @ v5.0.0](https://huggingface.co/MojganMadadikhaljan/LIANet/tree/v5.0.0) |
| `v1.0.1` (LIANet) | [LIANet-dataset @ v1.0.1](https://huggingface.co/datasets/MojganMadadikhaljan/LIANet-dataset/tree/v1.0.1) | — |

```bash
python scripts/download.py data                                  # all LIANet-MR tiles (~270 GB) -> $LIANET_DATA
python scripts/download.py data --tiles T11SMT T16REV            # only the BurnScars tiles
python scripts/download.py pretrained burnscars_joint_2regions   # -> $LIANET_RESULTS/released/
```

Data layout:

```
$LIANET_DATA/
  <TILE>/<YYYYMMDDTHHMMSS>.tif     Sentinel-2 L2A, 12 bands, 10 m, one file per acquisition
  masks/PASTIS/, masks/BurnScars/, masks/BuildingFootprints/   labels
  <TILE>_{train,val}_samples_10perc.json                         building-footprint splits
```

The data are derived from third-party products and keep their licences
(Copernicus Sentinel-2, PASTIS, HLS BurnScars, Microsoft Building Footprints);
see the dataset card.

## Pretraining

```bash
cd Pretraining/src
python main.py +experiment=paper_mr/burnscars_joint
```

See [Pretraining/README.md](Pretraining/README.md) for all setups, the exact
commands for every paper model, multi-GPU/accumulation behaviour and resuming
interrupted runs. `bash experiments/paper_mr/pretrain_all.sh` runs every paper
pretraining in order.

## Fine-tuning

```bash
cd Finetuning/src
python finetune.py task=burnscars pretrained=$LIANET_RESULTS/pretraining/burnscars_joint_2regions/latest \
    'source_regions=[T11SMT]' 'target_regions=[T16REV]'
```

See [Finetuning/README.md](Finetuning/README.md) for the tasks, the evaluation
protocol and how to run all paper experiments.

## Citation

```bibtex
@InProceedings{Madadikhaljan_2026_CVPRW,
  author    = {Madadikhaljan, Mojgan and Prexl, Jonathan and Wittmann, Isabelle and Albrecht, Conrad M. and Schmitt, Michael},
  title     = {Location Is All You Need: Continuous Spatiotemporal Neural Representations of Earth Observation Data},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  year      = {2026},
  pages     = {8000-8010}
}
```

## License

MIT, see [LICENSE.md](LICENSE.md).
