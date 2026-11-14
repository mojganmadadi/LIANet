"""Create the train/val sample lists of the building-footprint tasks.

Patch locations (128 x 128 at 10 m) with more than 10 % building pixels are
kept; 20 % of the locations are held out for validation (seed 42), and every
location is used with every acquisition date of the tile. Writes
<data_root>/<tile>_{train,val}_samples_10perc.json.

    python make_building_splits.py --data-root $LIANET_DATA
"""
import argparse
import json
import os
import random

import numpy as np
import rasterio as rio
from rasterio.windows import Window

LABELS = {
    "T31TFM": "T31TFM_20180920T104019_microsoft_buildings_2p5m.tif",
    "T32ULU": "T32ULU_20180917T103019_microsoft_buildings_2p5m.tif",
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=os.environ.get("LIANET_DATA", "/home/user/data"))
    p.add_argument("--out-dir", default=None, help="default: data root")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--min-building-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out_dir = args.out_dir or args.data_root

    patch, image_size, scale = 128, 10980, 4
    random.seed(args.seed)
    for region, label_name in LABELS.items():
        label_path = os.path.join(args.data_root, "masks", "BuildingFootprints", label_name)
        time_strs = sorted(f for f in os.listdir(os.path.join(args.data_root, region)) if "BF" not in f)

        locations = []
        with rio.open(label_path) as src:
            for y in range(0, image_size - patch, patch):
                for x in range(0, image_size - patch, patch):
                    lbl = src.read(1, window=Window(x * scale, y * scale, patch * scale, patch * scale))
                    frac = float((lbl > 0).mean()) if lbl.dtype != np.bool_ else float(lbl.mean())
                    if frac > args.min_building_frac:
                        locations.append({"region": region, "y": int(y), "x": int(x), "building_frac_160": frac})

        random.shuffle(locations)
        n_val = int(len(locations) * args.val_frac)
        splits = {"val": locations[:n_val], "train": locations[n_val:]}
        expanded = {}
        for name in ("train", "val"):
            expanded[name] = [{**loc, "sample_idx": i, "time_str": t}
                              for loc in splits[name] for i, t in enumerate(time_strs)]
        for name in ("train", "val"):
            random.shuffle(expanded[name])
            path = os.path.join(out_dir, f"{region}_{name}_samples_10perc.json")
            with open(path, "w") as f:
                json.dump(expanded[name], f, indent=2)
            print(f"{region} {name}: {len(splits[name])} locations, {len(expanded[name])} samples -> {path}")


if __name__ == "__main__":
    main()
