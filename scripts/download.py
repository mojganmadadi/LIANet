"""Download the LIANet-MR data and pretrained models from Hugging Face.

    python scripts/download.py data --tiles T11SMT T16REV      # BurnScars tiles + labels
    python scripts/download.py data                            # all LIANet-MR tiles (~270 GB)
    python scripts/download.py pretrained burnscars_joint_2regions
    python scripts/download.py finetuned                       # all fine-tuned heads / baselines

Data go to $LIANET_DATA, models to $LIANET_RESULTS/released/. A released
pretrained model can be used directly for fine-tuning:

    python Finetuning/src/finetune.py task=burnscars \
        pretrained=$LIANET_RESULTS/released/pretraining/burnscars_joint_2regions ...
"""
import argparse
import os

from huggingface_hub import snapshot_download

DATA_REPO = "MojganMadadikhaljan/LIANet-dataset"
MODEL_REPO = "MojganMadadikhaljan/LIANet"
REVISION = "v5.0.0"
MR_TILES = ["T11SMT", "T16REV", "T30UXV", "T31TFJ", "T31TFM", "T32ULU"]
LABELS = {
    "T11SMT": ["masks/BurnScars/T11SMT/*"], "T16REV": ["masks/BurnScars/T16REV/*"],
    "T30UXV": ["masks/PASTIS/T30UXV/*"], "T31TFJ": ["masks/PASTIS/T31TFJ/*"],
    "T31TFM": ["masks/PASTIS/T31TFM/*", "masks/BuildingFootprints/T31TFM_*", "T31TFM_*_samples_10perc.json"],
    "T32ULU": ["masks/PASTIS/T32ULU/*", "masks/BuildingFootprints/T32ULU_*", "T32ULU_*_samples_10perc.json"],
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["data", "pretrained", "finetuned"])
    p.add_argument("names", nargs="*", help="pretrained: model names (default: all)")
    p.add_argument("--tiles", nargs="+", default=MR_TILES, choices=MR_TILES)
    p.add_argument("--revision", default=REVISION)
    args = p.parse_args()

    if args.what == "data":
        patterns = ["masks/PASTIS/metadata.geojson"]
        for tile in args.tiles:
            patterns += [f"{tile}/*"] + LABELS[tile]
        out = os.environ.get("LIANET_DATA", os.path.expanduser("~/Data/LIANet_data"))
        snapshot_download(DATA_REPO, repo_type="dataset", revision=args.revision,
                          allow_patterns=patterns, local_dir=out)
    else:
        out = os.path.join(os.environ.get("LIANET_RESULTS", os.path.expanduser("~/Results/LIANet_results")),
                           "released")
        if args.what == "pretrained":
            patterns = [f"pretraining/{n}/*" for n in args.names] or ["pretraining/*"]
        else:
            patterns = ["finetuning/*"]
        snapshot_download(MODEL_REPO, revision=args.revision, local_dir=out,
                          allow_patterns=patterns + ["index.json"])
    print(f"Downloaded to {out}")


if __name__ == "__main__":
    main()
