"""Collect fine-tuning results into paper-style tables.

    python summarize.py                       # $LIANET_RESULTS/finetuning
    python summarize.py --root /path/to/finetuning --csv runs.csv

Every run directory <task>/<model>/<sources>_to_<targets>/[fold<k>/]seed<s>/
contributes one row per target region. Rows are averaged with equal weight
over targets, source/target pairs, folds and seeds, separately for each task,
model (incl. pretrained model) and number of source regions.
"""
import argparse
import csv
import glob
import json
import os
import statistics
from collections import defaultdict

SEGMENTATION = ("jaccard_macro", "precision_macro", "f1_macro")
REGRESSION = ("mae", "mse")


def collect(root):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "**", "results.json"), recursive=True)):
        rel = os.path.relpath(os.path.dirname(path), root).split(os.sep)
        task, model, pair = rel[0], rel[1], rel[2]
        fold = next((p[4:] for p in rel[3:] if p.startswith("fold")), "")
        seed = next((p[4:] for p in rel[3:] if p.startswith("seed")), "")
        sources = pair.split("_to_")[0].split("+")
        with open(path) as f:
            result = json.load(f)
        for target, metrics in result["targets"].items():
            rows.append({"task": task, "model": model, "n_sources": len(sources),
                         "sources": "+".join(sources), "target": target, "fold": fold,
                         "seed": seed, **metrics})
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["task"], r["model"], r["n_sources"])].append(r)
    table = []
    for (task, model, n_src), rs in sorted(groups.items()):
        keys = REGRESSION if "mae" in rs[0] else SEGMENTATION
        entry = {"task": task, "model": model, "n_sources": n_src, "runs": len(rs)}
        for k in keys:
            values = [float(r[k]) for r in rs]
            entry[k] = statistics.mean(values)
            entry[k + "_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        table.append(entry)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.path.join(os.environ.get("LIANET_RESULTS", "/home/user/results"),
                                                       "finetuning"))
    parser.add_argument("--csv", help="also write all per-run rows to this CSV file")
    args = parser.parse_args()

    rows = collect(args.root)
    if not rows:
        raise SystemExit(f"No results.json found under {args.root}")
    if args.csv:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    print("| task | model | sources | runs | IoU | Prec | F1 | MAE | MSE |")
    print("|---|---|---|---|---|---|---|---|---|")
    for e in summarize(rows):
        cell = lambda k: f"{e[k]:.3f} ± {e[k + '_std']:.3f}" if k in e else ""
        print(f"| {e['task']} | {e['model']} | {e['n_sources']} | {e['runs']} | "
              f"{cell('jaccard_macro')} | {cell('precision_macro')} | {cell('f1_macro')} | "
              f"{cell('mae')} | {cell('mse')} |")


if __name__ == "__main__":
    main()
