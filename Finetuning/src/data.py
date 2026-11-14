"""Downstream datasets of the LIANet-MR paper.

Every sample is a 128 x 128 Sentinel-2 patch with its pixel position in the
tile (`x_s2`, `y_s2`), acquisition date (`delta_days` since 2015-01-01), the
tile name (`region`) and the label. LIANet uses position, date and region;
the UNet baselines use the image (`s2data`).

Splits
------
PASTIS              the five PASTIS folds of each tile; fold k is held out
                    (`split="train"`: folds != k, `split="val"`: fold k).
BurnScars           fixed acquisition dates per tile (BURNSCARS_SPLITS),
                    patches without burned pixels are skipped.
Building footprints 20 % of patch locations with > 10 % building pixels are
(binary / density)  held out; the lists are in <data>/<tile>_<split>_samples_10perc.json
                    (created by scripts/make_building_splits.py).
"""
import glob
import json
import os
from datetime import datetime

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.windows import Window, from_bounds
from rasterio.windows import bounds as window_bounds
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

T0 = datetime(2015, 1, 1)
PATCH = 128


def preprocess_s2(patch):
    patch = patch.astype(np.float32)
    patch = (patch - 1000) / 10000
    return np.clip(patch, 0, 1)


def days_since_t0(file_name: str) -> float:
    dt = datetime.strptime(os.path.splitext(os.path.basename(file_name))[0], "%Y%m%dT%H%M%S")
    return (dt - T0).total_seconds() / 86400.0


# ---------------------------------------------------------------------------
# PASTIS (agricultural parcels, 19 classes, void -> ignore)
# ---------------------------------------------------------------------------

class PASTIS(Dataset):
    """PASTIS semantic segmentation on one or more Sentinel-2 tiles.

    val_fold=k: split "train" uses folds != k, split "val" uses fold k.
    val_fold=None: all folds.
    """
    IGNORE_INDEX = 255
    VOID_CLASS = 19

    def __init__(self, data_root, tiles, split, val_fold=None, labels_dir="masks/PASTIS"):
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        metadata = gpd.read_file(os.path.join(data_root, labels_dir, "metadata.geojson"))
        fold_col = "fold" if "fold" in metadata.columns else "Fold"
        patch_ids_are_int = metadata["ID_PATCH"].dtype.kind in "iu"
        fold_of = dict(zip(metadata["ID_PATCH"], metadata[fold_col]))

        self.samples = []
        for tile in tiles:
            image_dir = os.path.join(data_root, tile)
            label_dir = os.path.join(data_root, labels_dir, tile)
            images = sorted(f for f in os.listdir(image_dir) if f.endswith(".tif"))
            label_files = sorted(f for f in os.listdir(label_dir) if f.endswith(".tif"))
            if not images or not label_files:
                raise FileNotFoundError(f"Missing PASTIS images or labels for {tile}")

            # Labels and their pixel position in the tile.
            labels = []
            with rasterio.open(os.path.join(image_dir, images[0])) as ref:
                ref_transform = ref.transform
            for name in label_files:
                pid = name.split("_")[1].split(".")[0]
                pid = int(pid) if patch_ids_are_int and pid.isdigit() else pid
                fold = int(fold_of[pid])
                if val_fold is not None and ((split == "train") == (fold == val_fold)):
                    continue
                with rasterio.open(os.path.join(label_dir, name)) as lds:
                    label = lds.read().squeeze()
                    row, col = rasterio.transform.rowcol(ref_transform, lds.bounds.left, lds.bounds.top)
                valid = ((label >= 0) & (label <= self.VOID_CLASS)) | (label == self.IGNORE_INDEX)
                assert valid.all(), f"Unexpected PASTIS labels: {np.unique(label[~valid])}"
                label[label == self.VOID_CLASS] = self.IGNORE_INDEX
                labels.append((pid, fold, int(row), int(col), label))

            for image in tqdm(images, desc=f"PASTIS {tile} {split}", leave=False):
                t = days_since_t0(image)
                with rasterio.open(os.path.join(image_dir, image)) as ids:
                    for pid, fold, row, col, label in labels:
                        self.samples.append({
                            "delta_days": t, "x": col, "y": row, "region": tile,
                            "image": ids.read(window=Window(col, row, PATCH, PATCH)),
                            "label": label, "fold": fold,
                        })
        if not self.samples:
            raise ValueError(f"No PASTIS samples for tiles={tiles} split={split} val_fold={val_fold}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "delta_days": torch.tensor(s["delta_days"], dtype=torch.float32),
            "x_s2": s["x"], "y_s2": s["y"], "region": s["region"],
            "s2data": preprocess_s2(s["image"]),
            "label": s["label"].astype(np.int64),
        }


# ---------------------------------------------------------------------------
# BurnScars (binary)
# ---------------------------------------------------------------------------

BURNSCARS_SPLITS = {
    "T11SMT": {
        "train": ["20180603T182919", "20180906T182911", "20191021T183411", "20200712T182919",
                  "20200905T182921", "20201015T183341", "20201104T183541"],
        "val": ["20191105T183539", "20210905T182919"],
    },
    "T16REV": {
        "train": ["20180405T161859", "20190321T161949", "20190410T161839", "20190614T161901",
                  "20200409T161901", "20211110T162521"],
        "val": ["20180510T161901", "20190515T161901", "20200229T162211", "20210509T161829"],
    },
}


class BurnScars(Dataset):
    """HLS BurnScars labels on Sentinel-2 acquisitions of the same dates.

    The 1536 x 1536 px label scenes are cut into 128 x 128 patches; patches
    without any burned pixel are skipped.
    """

    def __init__(self, data_root, tiles, split, labels_dir="masks/BurnScars", **_):
        self.samples = []
        offsets = range(0, 1536, PATCH)
        for tile in tiles:
            for date in BURNSCARS_SPLITS[tile][split]:
                image_path = os.path.join(data_root, tile, f"{date}.tif")
                label_path = os.path.join(data_root, labels_dir, tile, f"{date}_mask_10m.tif")
                t = days_since_t0(image_path)
                with rasterio.open(image_path) as ids, rasterio.open(label_path) as lds:
                    for x in offsets:
                        for y in offsets:
                            lwin = Window(x, y, PATCH, PATCH)
                            label = lds.read(window=lwin)
                            swin = from_bounds(*window_bounds(lwin, transform=lds.transform),
                                               transform=ids.transform)
                            image = ids.read(window=swin)
                            assert label.shape[1:] == (PATCH, PATCH) and image.shape[1:] == (PATCH, PATCH)
                            label[label == -1] = 0
                            assert set(np.unique(label)).issubset({0, 1}), np.unique(label)
                            if label.sum() == 0:
                                continue
                            self.samples.append({
                                "delta_days": t, "x": int(swin.col_off), "y": int(swin.row_off),
                                "region": tile, "image": image, "label": label.squeeze(),
                            })
        if not self.samples:
            raise ValueError(f"No BurnScars samples for tiles={tiles} split={split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "delta_days": torch.tensor(s["delta_days"], dtype=torch.float32),
            "x_s2": s["x"], "y_s2": s["y"], "region": s["region"],
            "s2data": preprocess_s2(s["image"]),
            "label": s["label"].astype(np.int64),
        }


# ---------------------------------------------------------------------------
# Building footprints (binary at 2.5 m) and building density (regression at 10 m)
# ---------------------------------------------------------------------------

class Buildings(Dataset):
    """Microsoft building footprints on PASTIS tiles.

    mode="binary":  2.5 m building mask (512 x 512 label per 128 x 128 patch).
    mode="density": fraction of building pixels per 10 m pixel (128 x 128).
    """
    LABEL_SCALE = 4

    def __init__(self, data_root, tiles, split, mode, labels_dir="masks/BuildingFootprints", **_):
        if mode not in ("binary", "density"):
            raise ValueError("mode must be 'binary' or 'density'")
        self.data_root = data_root
        self.mode = mode
        self.label_paths = {}
        self.samples = []
        for tile in tiles:
            matches = sorted(glob.glob(os.path.join(data_root, labels_dir, f"{tile}_*buildings*.tif")))
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected one building label raster for {tile}, found {matches}")
            self.label_paths[tile] = matches[0]
            split_file = os.path.join(data_root, f"{tile}_{split}_samples_10perc.json")
            with open(split_file) as f:
                for s in json.load(f):
                    self.samples.append({"region": tile, "x": int(s["x"]), "y": int(s["y"]),
                                         "time_str": s["time_str"]})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        k = self.LABEL_SCALE
        with rasterio.open(os.path.join(self.data_root, s["region"], s["time_str"])) as src:
            image = src.read(window=Window(s["x"], s["y"], PATCH, PATCH))
        with rasterio.open(self.label_paths[s["region"]]) as src:
            label = src.read(1, window=Window(s["x"] * k, s["y"] * k, PATCH * k, PATCH * k)) > 0
        if self.mode == "binary":
            label = label.astype(np.int64)
        else:
            label = label.astype(np.float32).reshape(PATCH, k, PATCH, k).mean(axis=(1, 3))
        return {
            "delta_days": torch.tensor(days_since_t0(s["time_str"]), dtype=torch.float32),
            "x_s2": s["x"], "y_s2": s["y"], "region": s["region"],
            "s2data": preprocess_s2(image),
            "label": label,
        }


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------

class RegionBatchSampler(Sampler):
    """Shuffled batches whose samples all come from the same region, so LIANet
    uses one hash table per batch (with one source region this is ordinary
    shuffled batching)."""

    def __init__(self, dataset, batch_size, shuffle=True, generator=None):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = generator
        self.indices_by_region = {}
        for index, sample in enumerate(dataset.samples):
            self.indices_by_region.setdefault(sample["region"], []).append(index)

    def __iter__(self):
        batches = []
        for indices in self.indices_by_region.values():
            if self.shuffle:
                order = torch.randperm(len(indices), generator=self.generator).tolist()
                indices = [indices[i] for i in order]
            batches += [indices[i:i + self.batch_size] for i in range(0, len(indices), self.batch_size)]
        if self.shuffle:
            order = torch.randperm(len(batches), generator=self.generator).tolist()
            batches = [batches[i] for i in order]
        yield from batches

    def __len__(self):
        return sum((len(v) + self.batch_size - 1) // self.batch_size
                   for v in self.indices_by_region.values())


def build_dataset(task_cfg, data_root, tiles, split, val_fold=None):
    name = task_cfg.dataset
    if name == "pastis":
        return PASTIS(data_root, tiles, split, val_fold=val_fold)
    if name == "burnscars":
        return BurnScars(data_root, tiles, split)
    if name == "buildings_binary":
        return Buildings(data_root, tiles, split, mode="binary")
    if name == "buildings_density":
        return Buildings(data_root, tiles, split, mode="density")
    raise ValueError(f"Unknown dataset {name}")
