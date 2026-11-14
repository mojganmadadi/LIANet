"""Write the fine-tuning runs of the LIANet-MR paper as a job file (one
`finetune.py` argument list per line).

    python experiments/paper_mr/finetune_jobs.py --tables 1 2 3 > jobs.txt
    bash experiments/run_jobs.sh jobs.txt                 # local GPUs
    sbatch --array=1-$(wc -l < jobs.txt) env/slurm/finetune_array.sbatch jobs.txt

Pretrained models are taken from $LIANET_RESULTS/pretraining/<experiment>/latest
(see Pretraining/README.md); pass --pretrained-root to use downloaded ones.
Protocol: final model after a fixed number of epochs, evaluated on the
held-out split of each target region (see Finetuning/README.md).
"""
import argparse
import itertools
import os

SEEDS = [42, 111, 222, 333, 444]
FOLDS = [1, 2, 3, 4, 5]
PASTIS_TILES = ["T31TFJ", "T32ULU", "T31TFM", "T30UXV"]
BURNSCARS_PAIRS = [("T11SMT", "T16REV"), ("T16REV", "T11SMT")]
BUILDING_PAIRS = [("T31TFM", "T32ULU"), ("T32ULU", "T31TFM")]
MODELS = ["lianet", "unet", "micro_unet"]


def job(task, model, sources, targets, seed, pretrained=None, fold=None):
    args = [f"task={task}", f"model={model}",
            f"source_regions=[{','.join(sources)}]", f"target_regions=[{','.join(targets)}]",
            f"seed={seed}"]
    if model == "lianet":
        args.append(f"pretrained={pretrained}")
    if fold is not None:
        args.append(f"val_fold={fold}")
    return " ".join(args)


def pastis_jobs(model, pretrained, n_sources):
    for target in PASTIS_TILES:
        others = [t for t in PASTIS_TILES if t != target]
        for sources in itertools.combinations(others, n_sources):
            for fold in FOLDS:
                for seed in SEEDS:
                    yield job("pastis", model, sources, [target], seed, pretrained, fold)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS,
                   help="Table 1 models (Tables 2 and 3 use LIANet only)")
    p.add_argument("--pretrained-root",
                   default=os.path.join(os.environ.get("LIANET_RESULTS", "/home/user/results"), "pretraining"))
    args = p.parse_args()
    pre = lambda name: os.path.join(args.pretrained_root, name, "latest")
    jobs = []

    if 1 in args.tables:  # cross-region transfer, one source region
        for model in args.models:
            for s, t in BURNSCARS_PAIRS:
                jobs += [job("burnscars", model, [s], [t], seed, pre("burnscars_joint_2regions")) for seed in SEEDS]
            for task in ("buildings_binary", "buildings_density"):
                for s, t in BUILDING_PAIRS:
                    jobs += [job(task, model, [s], [t], seed, pre("pastis_joint_4regions")) for seed in SEEDS]
            jobs += pastis_jobs(model, pre("pastis_joint_4regions"), 1)

    if 2 in args.tables:  # joint vs sequential pretraining (BurnScars)
        for first, second in BURNSCARS_PAIRS:
            name = f"burnscars_sequential_{first}_to_{second}"
            for s, t in BURNSCARS_PAIRS:
                jobs += [job("burnscars", "lianet", [s], [t], seed, pre(name)) for seed in SEEDS]

    if 3 in args.tables:  # number of source regions (PASTIS); 1 source = Table 1
        for n in (2, 3):
            jobs += pastis_jobs("lianet", pre("pastis_joint_4regions"), n)

    print("\n".join(dict.fromkeys(jobs)))  # de-duplicated, order kept


if __name__ == "__main__":
    main()
