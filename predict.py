"""Run the trained model on a few test images and save the predictions next to the real clear image.

    uv run python predict.py                     # the 10 images in demo/, 1-2 minutes on a laptop CPU
    uv run python predict.py --fast              # one pass per image instead of eight, about 8x faster
    uv run python predict.py --root <raw> --index <derived>/index.csv --n 10 --seed 0
                                                 # 10 random test images from the full dataset

Writes into --out (default predictions/):
  <id>.png      radar | cloudy photo | our output | real clear photo | predicted cloud map,
                with PSNR and SSIM of the cloudy photo and of our output against the clear photo
  <id>.tif      our output, 13 bands, same scale as the Sentinel-2 files (reflectance x 10000)
  summary.csv   PSNR, SSIM, MAE and SAM per image (cloudy input and ours), then the mean

Scores use the same code as evaluate.py, so with eight-view averaging (the default) they match the
per-image numbers in results/run1/test/model_per_image.csv.
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import rasterio
import torch

import config
from dataset import read, scale_s1, scale_s2
from evaluate import METRICS, load_model, predict, score

ROOT = Path(__file__).resolve().parent
HEADLINE = ["psnr", "ssim", "mae", "sam"]


def load(root, row):
    clear_raw = read(root / row["s2"])
    return {
        "cloudy": torch.from_numpy(scale_s2(read(root / row["s2_cloudy"]))),
        "radar": torch.from_numpy(scale_s1(read(root / row["s1"]))),
        "clear": torch.from_numpy(scale_s2(clear_raw)),
        "valid": torch.from_numpy(~(clear_raw == 0).all(0)),
    }


def scores(pred, sample):
    """Headline metrics of one image, as evaluate.py computes them (pixel-split metrics are not needed)."""
    everywhere = torch.ones_like(sample["valid"])
    s = score(pred.double(), sample["clear"].double(), sample["valid"], everywhere, everywhere)
    return {m: s[m] for m in METRICS}


def rgb(image):
    """True colour (B4, B3, B2), brightened as in evaluate.py's example sheet."""
    return (image[config.RGB].permute(1, 2, 0).clamp(0, 0.3) / 0.3).numpy()


def save_png(path, sample, pred, prob, base, ours, title):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(15, 3.6), layout="constrained")
    axes = figure.subplots(1, 5)
    axes[0].imshow(sample["radar"][0].numpy(), cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(rgb(sample["cloudy"]))
    axes[2].imshow(rgb(pred))
    axes[3].imshow(rgb(sample["clear"]))
    axes[4].imshow(prob[0].numpy(), cmap="gray", vmin=0, vmax=1)
    labels = ["Radar (VV)",
              f"Cloudy photo\n{base['psnr']:.2f} dB · SSIM {base['ssim']:.3f}",
              f"Our output\n{ours['psnr']:.2f} dB · SSIM {ours['ssim']:.3f}",
              "Real clear photo\n(ground truth)",
              "Predicted cloud map\n(white = cloud)"]
    for ax, label in zip(axes, labels):
        ax.set_title(label, fontsize=11)
        ax.set_axis_off()
    figure.supxlabel(title, fontsize=11)
    figure.savefig(path, dpi=110, bbox_inches="tight", pad_inches=0.15)


def save_tif(path, reference, pred):
    with rasterio.open(reference) as src:
        profile = src.profile
    profile.update(dtype="uint16", count=pred.shape[0])
    with rasterio.open(path, "w", **profile) as dst:
        dst.write((pred.numpy() * config.S2_CLIP[1]).round().astype(np.uint16))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT / "demo", help="folder with the ROIs* folders")
    parser.add_argument("--index", type=Path, help="index.csv (default: <root>/index.csv)")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "demo/best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "predictions")
    parser.add_argument("--n", type=int, help="pick N random test images (default: all in the index)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fast", action="store_true", help="one pass per image instead of eight views")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    with open(args.index or args.root / "index.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split", "test") == "test"]
    if args.n is not None and args.n < len(rows):
        rows = sorted(random.Random(args.seed).sample(rows, args.n), key=lambda r: r["id"])
    if not rows:
        raise SystemExit("no test images in the index")

    model, _ = load_model(args.checkpoint, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    table = []
    for i, row in enumerate(rows, 1):
        sample = load(args.root, row)
        cloudy, radar = sample["cloudy"][None].to(args.device), sample["radar"][None].to(args.device)
        raw, prob, _ = predict(model, cloudy, radar, tta=not args.fast)
        pred, prob = raw[0].cpu(), prob[0].cpu()
        base, ours = scores(sample["cloudy"], sample), scores(pred, sample)
        title = row["id"]
        if row.get("coverage"):
            title += f"  ·  {float(row['coverage']):.0%} cloud (s2cloudless)"
        save_png(args.out / f"{row['id']}.png", sample, pred, prob, base, ours, title)
        save_tif(args.out / f"{row['id']}.tif", args.root / row["s2"], pred)
        table.append({"id": row["id"], **{f"cloudy_{m}": base[m] for m in HEADLINE},
                      **{f"ours_{m}": ours[m] for m in HEADLINE}})
        print(f"[{i}/{len(rows)}] {row['id']}: cloudy {base['psnr']:.2f} dB -> ours {ours['psnr']:.2f} dB")

    fields = list(table[0])
    mean = {"id": "mean", **{k: float(np.mean([t[k] for t in table])) for k in fields[1:]}}
    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for t in table + [mean]:
            writer.writerow({k: v if k == "id" else f"{v:.4f}" for k, v in t.items()})
    print(f"mean over {len(table)} images: cloudy {mean['cloudy_psnr']:.2f} dB -> ours {mean['ours_psnr']:.2f} dB")
    print(f"wrote {len(table)} PNGs, TIFs and summary.csv to {args.out}")


if __name__ == "__main__":
    main()
