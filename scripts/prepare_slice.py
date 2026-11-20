"""Copy a small, spatially validated set of complete triplets from downloaded raw data."""

import argparse
import shutil
import tempfile
from pathlib import Path

from build_index import inventory, read, validate_grid


def prepare(root, out, samples=64, scenes=4):
    root, out = Path(root), Path(out)
    if samples < 1 or scenes < 1:
        raise ValueError("samples and scenes must be positive")
    if out.exists():
        raise ValueError(f"destination already exists: {out}; choose a new slice directory")
    entries, _ = inventory(root)
    groups = [items for items in entries.values() if items][:scenes]
    # Round-robin so a multi-scene slice actually contains several locations.
    items = []
    for index in range(max((len(group) for group in groups), default=0)):
        for group in groups:
            if index < len(group):
                items.append(group[index])
            if len(items) == samples:
                break
        if len(items) == samples:
            break
    if len(items) < samples:
        raise ValueError(f"only {len(items)} complete triplets in selected scenes; requested {samples}")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=out.name + "-", dir=out.parent))
    try:
        for sid, *paths in items:
            profiles = [read(root / p, bands)[2] for p, bands in zip(paths, (2, 13, 13))]
            validate_grid(profiles, sid)
            for p in paths:
                dst = staging / p
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / p, dst)
        for folder in staging.iterdir():
            (folder / ".done").touch()
        staging.rename(out)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"Wrote {len(items)} matched triplets to {out}")
    return len(items)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--scenes", type=int, default=4)
    args = ap.parse_args()
    prepare(args.root, args.out, args.samples, args.scenes)
