"""Build index.csv and the s2cloudless masks for SEN12MS-CR. Run once, on a machine with many cores.

Usage: uv run python scripts/build_index.py --root /vol/data/raw --out /vol/data/derived --workers 32

Writes:
  <out>/masks/<scene>/<radar file name>   cloud probability, uint8 (0-255)
  <out>/index/<scene>.csv                 one file per finished scene (re-running skips these)
  <out>/index.csv                         all scenes merged
  <out>/missing_triplets.csv              patches missing a modality (left out of the index)
Raw paths in the CSV are relative to --root, mask paths relative to --out.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"  # one thread per worker process

import argparse
import csv
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import rasterio
from s2cloudless import S2PixelCloudDetector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

FIELDS = ["id", "split", "s1", "s2", "s2_cloudy", "mask", "coverage",
          "invalid_s1", "invalid_s2", "invalid_s2_cloudy", "anyzero_s2", "anyzero_s2_cloudy"]
MODALITIES = ("s1", "s2", "s2_cloudy")
BATCH = 32  # patches per s2cloudless call
TEST_PATCHES = 7893  # SEN12MS-CR paper


def inventory(root):
    """Match files across all three modalities. Returns ({scene: [(id, s1, s2, s2_cloudy)]}, [missing rows])."""
    patches = {}
    for season in config.SEASONS:
        for mod in MODALITIES:
            for path in sorted(root.glob(f"{season}_{mod}/*/*.tif")):
                m = re.fullmatch(rf"{season}_{mod}_(\d+)_(p\d+)\.tif", path.name)
                if not m or path.parent.name != f"{mod}_{m[1]}":
                    raise ValueError(f"unexpected file: {path}")
                key = (f"{season}_s1/s1_{m[1]}", f"{season}_{m[1]}_{m[2]}")
                patches.setdefault(key, {})[mod] = str(path.relative_to(root))
    scenes, missing = {}, []
    for (scene, sid), paths in sorted(patches.items()):
        absent = [m for m in MODALITIES if m not in paths]
        if absent:
            missing.append(dict(id=sid, scene=scene, missing_modalities=";".join(absent)))
        else:
            scenes.setdefault(scene, []).append((sid, *(paths[m] for m in MODALITIES)))
    return scenes, missing


def split_of(scene):
    return "test" if scene in config.SPLITS["test"] else "val" if scene in config.SPLITS["val"] else "train"


def read(path, bands):
    with rasterio.open(path) as f:
        if (f.count, f.height, f.width) != (bands, config.PATCH, config.PATCH):
            raise ValueError(f"bad shape: {path}")
        return f.read(), f.transform, f.profile


def validate_grid(profiles, sid):
    a = profiles[0]
    if a["crs"] is None or any(p["crs"] != a["crs"] or p["transform"] != a["transform"] for p in profiles[1:]):
        raise ValueError(f"files do not line up (CRS/transform): {sid}")


def process_scene(root, out, scene, items):
    """Index one scene and write its masks. Returns the number of samples."""
    det = S2PixelCloudDetector(**config.S2CLOUDLESS)
    rows = []
    for i in range(0, len(items), BATCH):
        batch = items[i:i + BATCH]
        cloudy = []
        for sid, s1, s2, s2c in batch:
            r, _, p1 = read(root / s1, len(config.S1_BANDS))
            c, _, p2 = read(root / s2, len(config.S2_BANDS))
            k, _, p3 = read(root / s2c, len(config.S2_BANDS))
            validate_grid([p1, p2, p3], sid)
            rows.append(dict(
                id=sid, split=split_of(scene), s1=s1, s2=s2, s2_cloudy=s2c,
                mask=f"masks/{s1}",
                invalid_s1=(~np.isfinite(r)).any(0).mean(),
                invalid_s2=(c == 0).all(0).mean(),
                invalid_s2_cloudy=(k == 0).all(0).mean(),
                anyzero_s2=(c == 0).any(0).mean(),
                anyzero_s2_cloudy=(k == 0).any(0).mean(),
            ))
            cloudy.append((k, p3))
        x = np.stack([k for k, _ in cloudy]).astype(np.float32)
        x = np.clip(x, *config.S2_CLIP) / config.S2_CLIP[1]
        prob = det.get_cloud_probability_maps(np.moveaxis(x, 1, -1), num_threads=1)  # N, H, W
        prob[x.max((1, 2, 3)) == 0] = 1.0  # blank image: fully cloudy, as in the official loader
        mask = det.get_mask_from_prob(prob)
        for row, (_, prof), pr, m in zip(rows[-len(batch):], cloudy, prob, mask):
            row["coverage"] = m.mean()
            dst = out / row["mask"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            prof = dict(prof, count=1, dtype="uint8", compress="deflate", nodata=None)
            with rasterio.open(dst, "w", **prof) as f:
                f.write(np.round(pr * 255).astype(np.uint8)[None])
    write_csv(scene_csv(out, scene), rows)  # written last: its existence marks the scene finished
    return len(rows)


def scene_csv(out, scene):
    return out / "index" / f"{scene.replace('/', '__')}.csv"


def write_csv(path, rows, fields=FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})
    tmp.rename(path)


def preflight(root, out, allow_partial=False):
    """Check the download, match the files and return {scene: items}. Full runs need all 175 official scenes."""
    seasons = config.SEASONS if not allow_partial else [s for s in config.SEASONS if (root / f"{s}_s1").is_dir()]
    if not any((root / f"{s}_s1").is_dir() for s in config.SEASONS):
        sys.exit(f"no season folders in {root}: wrong --root?")
    not_done = [f"{s}_{m}" for s in seasons for m in MODALITIES if not (root / f"{s}_{m}" / ".done").is_file()]
    if not_done:
        sys.exit(f"download not finished (no .done marker): {', '.join(not_done)}")

    scenes, missing = inventory(root)
    write_csv(out / "missing_triplets.csv", missing, ["id", "scene", "missing_modalities"])
    if missing:
        print(f"{len(missing)} patches miss a modality and are left out; see {out / 'missing_triplets.csv'}")
    if not scenes:
        sys.exit("no complete triplets")
    expected = set().union(*config.SPLITS.values())
    if not allow_partial and set(scenes) != expected:
        sys.exit(f"scenes differ from the official lists: missing {sorted(expected - set(scenes))}, "
                 f"unexpected {sorted(set(scenes) - expected)}")
    return scenes


def summary(rows):
    print("\n== Summary")
    for split in ("train", "val", "test"):
        sel = [r for r in rows if r["split"] == split]
        n_sc = len({r["s1"].rsplit("/", 1)[0] for r in sel})
        print(f"{split}: {n_sc} scenes (official {len(config.SPLITS[split])}), {len(sel)} samples")
        if not sel:
            continue
        for col in FIELDS[7:]:
            v = np.array([float(r[col]) for r in sel])
            print(f"  {col:18s} samples > 0: {(v > 0).sum():6d}  > 0.5: {(v > 0.5).sum():6d}  "
                  f"== 1: {(v == 1).sum():6d}  mean: {v.mean():.5f}")
        cov = np.array([float(r["coverage"]) for r in sel])
        print(f"  coverage bins 0-20/20-40/40-60/60-80/80-100%: "
              f"{np.histogram(cov, bins=5, range=(0, 1))[0].tolist()}")
    n_test = sum(r["split"] == "test" for r in rows)
    if n_test != TEST_PATCHES:
        print(f"\nWARNING: {n_test} test samples, the paper has {TEST_PATCHES}. Investigate before comparing results.")


def build(root, out, workers, allow_partial=False):
    root, out = Path(root), Path(out)
    scenes = preflight(root, out, allow_partial)
    todo = [s for s in scenes if not scene_csv(out, s).exists()]
    print(f"{len(scenes)} scenes, {len(scenes) - len(todo)} already done", flush=True)
    # spawn: fresh worker processes, no thread pools inherited from the parent
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        futures = {ex.submit(process_scene, root, out, s, scenes[s]): s for s in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(todo)}] {futures[fut]}: {fut.result()} samples", flush=True)

    rows = []
    for s in scenes:
        with open(scene_csv(out, s), newline="") as f:
            rows += list(csv.DictReader(f))
    write_csv(out / "index.csv", rows)
    summary(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with the extracted ROIs* folders")
    ap.add_argument("--out", required=True, help="folder for masks and index.csv")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--allow-partial", action="store_true", help="subset of seasons/scenes (slices, tests)")
    a = ap.parse_args()
    build(a.root, a.out, a.workers, a.allow_partial)
