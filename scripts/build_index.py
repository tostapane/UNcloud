"""Build index.csv and the s2cloudless masks for SEN12MS-CR. Run once, on a machine with many cores.

Usage: uv run python scripts/build_index.py --root /vol/data/raw --out /vol/data/derived --workers 32

Writes:
  <out>/masks/<scene>/<radar file name>   cloud probability, uint8 (0-255)
  <out>/index/<scene>.csv                 one file per finished scene (re-running skips these)
  <out>/index.csv                         all scenes merged
Raw paths in the CSV are relative to --root, mask paths relative to --out.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process (LightGBM in s2cloudless)

import argparse
import csv
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from s2cloudless import S2PixelCloudDetector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

FIELDS = ["id", "split", "s1", "s2", "s2_cloudy", "mask", "coverage",
          "invalid_s1", "invalid_s2", "invalid_s2_cloudy", "anyzero_s2", "anyzero_s2_cloudy"]
BATCH = 32  # patches per s2cloudless call


def find_scenes(root):
    """Scenes are radar folders, e.g. 'ROIs1158_spring_s1/s1_106'."""
    return sorted(f"{s}_s1/{d.name}" for s in config.SEASONS
                  if (root / f"{s}_s1").is_dir()
                  for d in (root / f"{s}_s1").iterdir() if d.is_dir())


def split_of(scene):
    return "test" if scene in config.TEST else "val" if scene in config.VAL else "train"


def triplets(root, scene):
    """Yield (id, s1, s2, s2_cloudy) relative paths. Patches missing a partner are counted, not yielded."""
    season, folder = scene.split("_s1/")
    n = folder.split("_")[1]
    missing = 0
    out = []
    for f in sorted((root / scene).glob("*.tif")):
        p = re.search(r"_(p\d+)\.tif$", f.name).group(1)
        s1 = f"{scene}/{f.name}"
        s2 = f"{season}_s2/s2_{n}/{season}_s2_{n}_{p}.tif"
        s2c = f"{season}_s2_cloudy/s2_cloudy_{n}/{season}_s2_cloudy_{n}_{p}.tif"
        if (root / s2).is_file() and (root / s2c).is_file():
            out.append((f"{season}_{n}_{p}", s1, s2, s2c))
        else:
            missing += 1
    return out, missing


def read(path, bands):
    with rasterio.open(path) as f:
        assert (f.count, f.height, f.width) == (bands, config.PATCH, config.PATCH), f"bad shape: {path}"
        return f.read(), f.transform, f.profile


def process_scene(root, out, scene):
    """Index one scene and write its masks. Returns (number of samples, number of incomplete patches)."""
    det = S2PixelCloudDetector(**config.S2CLOUDLESS)
    items, missing = triplets(root, scene)
    rows = []
    for i in range(0, len(items), BATCH):
        batch = items[i:i + BATCH]
        cloudy = []
        for sid, s1, s2, s2c in batch:
            r, t1, _ = read(root / s1, len(config.S1_BANDS))
            c, t2, _ = read(root / s2, len(config.S2_BANDS))
            k, t3, prof = read(root / s2c, len(config.S2_BANDS))
            assert t1 == t2 == t3, f"files do not line up: {sid}"
            rows.append(dict(
                id=sid, split=split_of(scene), s1=s1, s2=s2, s2_cloudy=s2c,
                mask=f"masks/{s1}",
                invalid_s1=(~np.isfinite(r)).any(0).mean(),
                invalid_s2=(c == 0).all(0).mean(),
                invalid_s2_cloudy=(k == 0).all(0).mean(),
                anyzero_s2=(c == 0).any(0).mean(),
                anyzero_s2_cloudy=(k == 0).any(0).mean(),
            ))
            cloudy.append((k, prof))
        x = np.stack([k for k, _ in cloudy]).astype(np.float32)
        x = np.clip(x, *config.S2_CLIP) / config.S2_CLIP[1]
        prob = det.get_cloud_probability_maps(np.moveaxis(x, 1, -1))  # N, H, W
        prob[x.max((1, 2, 3)) == 0] = 1.0  # blank image: fully cloudy, as in the official loader
        mask = det.get_mask_from_prob(prob)
        for row, (_, prof), pr, m in zip(rows[-len(batch):], cloudy, prob, mask):
            row["coverage"] = m.mean()
            dst = out / row["mask"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            prof = dict(prof, count=1, dtype="uint8", compress="deflate", nodata=None)
            with rasterio.open(dst, "w", **prof) as f:
                f.write(np.round(pr * 255).astype(np.uint8)[None])
    write_csv(out / "index" / f"{scene.replace('/', '__')}.csv", rows)
    return len(rows), missing


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})
    tmp.rename(path)  # only finished scenes get a CSV


def summary(rows, scenes):
    print("\n== Summary")
    for split, want in [("train", 155), ("val", 10), ("test", 10)]:
        sel = [r for r in rows if r["split"] == split]
        n_sc = sum(split_of(s) == split for s in scenes)
        print(f"{split}: {n_sc} scenes (official {want}), {len(sel)} samples"
              + (" (paper: 7893)" if split == "test" else ""))
        if not sel:
            continue
        for col in FIELDS[7:]:
            v = np.array([float(r[col]) for r in sel])
            print(f"  {col:18s} samples > 0: {(v > 0).sum():6d}  > 0.5: {(v > 0.5).sum():6d}  "
                  f"== 1: {(v == 1).sum():6d}  mean: {v.mean():.5f}")
        cov = np.array([float(r["coverage"]) for r in sel])
        print(f"  coverage bins 0-20/20-40/40-60/60-80/80-100%: "
              f"{np.histogram(cov, bins=5, range=(0, 1))[0].tolist()}")
    for s in sorted(config.VAL | config.TEST):
        if s not in scenes:
            print(f"WARNING: official scene not found: {s}")


def build(root, out, workers):
    root, out = Path(root), Path(out)
    scenes = find_scenes(root)
    todo = [s for s in scenes if not (out / "index" / f"{s.replace('/', '__')}.csv").exists()]
    print(f"{len(scenes)} scenes, {len(scenes) - len(todo)} already done")
    with ProcessPoolExecutor(workers) as ex:
        futures = {s: ex.submit(process_scene, root, out, s) for s in todo}
        for i, (s, fut) in enumerate(futures.items(), 1):
            n, missing = fut.result()
            print(f"[{i}/{len(todo)}] {s}: {n} samples" + (f", {missing} incomplete skipped" if missing else ""))

    rows = []
    for s in scenes:
        with open(out / "index" / f"{s.replace('/', '__')}.csv", newline="") as f:
            rows += list(csv.DictReader(f))
    write_csv(out / "index.csv", rows)
    summary(rows, scenes)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with the extracted ROIs* folders")
    ap.add_argument("--out", required=True, help="folder for masks and index.csv")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    build(a.root, a.out, a.workers)
