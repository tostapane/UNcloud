"""PyTorch dataset over index.csv (built by scripts/build_index.py). See data.md, "Sample"."""

import csv
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

import config

S1_LO = np.array([lo for lo, _ in config.S1_CLIP], np.float32)[:, None, None]
S1_HI = np.array([hi for _, hi in config.S1_CLIP], np.float32)[:, None, None]


def read(path):
    with rasterio.open(path) as f:
        return f.read().astype(np.float32)


def scale_s1(x):
    bad = ~np.isfinite(x)
    x = (np.clip(x, S1_LO, S1_HI) - S1_LO) / (S1_HI - S1_LO)
    x[bad] = 0.0  # NaN and +-inf become 0, not the range ends
    return x


def scale_s2(x):
    return np.clip(x, *config.S2_CLIP) / config.S2_CLIP[1]


class SEN12MSCR(Dataset):
    """index_csv: path to index.csv (masks are looked up next to it).
    root: folder with the raw ROIs* folders.
    split: "train", "val" or "test". Train drops samples with a mostly invalid target; val and test keep all.
    augment: random flip and 90-degree rotation, the same for every image field.
    """

    def __init__(self, index_csv, root, split, augment=False):
        self.root = Path(root)
        self.derived = Path(index_csv).parent
        self.augment = augment
        with open(index_csv, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == split]
        if split == "train":
            rows = [r for r in rows if float(r["invalid_s2"]) <= config.MAX_INVALID_TARGET]
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        clear_raw = read(self.root / r["s2"])
        x = {
            "cloudy": scale_s2(read(self.root / r["s2_cloudy"])),
            "radar": scale_s1(read(self.root / r["s1"])),
            "clear": scale_s2(clear_raw),
            "cloud_prob": read(self.derived / r["mask"]) / 255.0,
            "valid": ~(clear_raw == 0).all(0, keepdims=True),
        }
        if self.augment:
            k = int(torch.randint(4, ()))
            flip = bool(torch.randint(2, ()))
            for name, a in x.items():
                a = np.rot90(a, k, axes=(1, 2))
                x[name] = a[:, :, ::-1] if flip else a
        out = {name: torch.from_numpy(np.ascontiguousarray(a)) for name, a in x.items()}
        out["coverage"] = torch.tensor(float(r["coverage"]))
        out["id"] = r["id"]
        return out
