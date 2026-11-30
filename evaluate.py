"""Score cloud removal per image with the UnCRtainTS benchmark metrics. Usage and definitions: evaluation.md.

    python evaluate.py --root data/raw --index data/derived/index.csv --split test --out results/baseline
    python evaluate.py --root data/raw --index data/derived/index.csv --split test --out results/run1 \\
        --checkpoint /volume/run1/best.pt --tta
"""

import argparse
import bisect
import csv
import hashlib
import json
import math
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import SEN12MSCR

UPSTREAM_REVISION = "5e1f1b58e993645e765b64e10b6e9c7ff828b36f"
UPSTREAM = f"PatrickTUM/UnCRtainTS@{UPSTREAM_REVISION}:model/src/learning/metrics.py"
METRIC_REVISION = "uncloud-eval-1"
TEST_PATCHES = 7893  # SEN12MS-CR paper

SSIM_WINDOW, SSIM_SIGMA = 11, 1.5
SSIM_C1, SSIM_C2 = 0.01 ** 2, 0.03 ** 2

METRICS = ["psnr", "ssim", "sam", "mae", "rmse"]
VALID_METRICS = [f"{m}_valid" for m in METRICS]
PIXEL_METRICS = ["mae_cloudy_px", "mae_clear_px", "ndvi_mae"]
SCORES = METRICS + VALID_METRICS + PIXEL_METRICS


def faithful(names):
    return [f"{n}_f" for n in names]


INFO = ["id", "split", "season", "coverage"]
EXTRA = ["n_valid_px", "n_cloudy_px", "n_clear_px", "cloudy_px_frac", "scene"]
BASELINE_FIELDS = INFO + METRICS + PIXEL_METRICS + VALID_METRICS + EXTRA
MODEL_FIELDS = (INFO + METRICS + faithful(METRICS) + PIXEL_METRICS + faithful(PIXEL_METRICS)
                + VALID_METRICS + faithful(VALID_METRICS) + ["pred_cloud_frac"] + EXTRA)

SEASONS = [s.split("_", 1)[1] for s in config.SEASONS]
COVERAGE_EDGES = [0.2, 0.4, 0.6, 0.8]
COVERAGE_BINS = ["[0.0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]"]
META_FIELDS = ["run_kind", "benchmark_check", "split", "n_split", "limit", "n_evaluated", "n_scenes",
               "index", "index_sha256", "checkpoint", "checkpoint_sha256", "checkpoint_step",
               "checkpoint_val_psnr", "model_args", "tta", "precision", "metric_revision",
               "upstream_metrics", "created_utc"]
SUMMARY_FIELDS = ["method", "group_by", "group", "metric", "mean", "n", "n_nan", "n_inf", "n_images",
                  "paired_mean", "paired_n"] + META_FIELDS
OUTPUTS = ["baseline_per_image.csv", "model_per_image.csv", "summary.csv"]
EXAMPLES = "examples.png"

# Eight views: k quarter turns, then an optional left-right flip
VIEWS = [(k, flip) for flip in (False, True) for k in range(4)]


def _filter(x, kernel):
    """Separable zero-padded filter of each channel of x (N, C, H, W) with the 1-D kernel along both axes."""
    c, r = x.shape[1], len(kernel) // 2
    x = F.conv2d(x, kernel.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(r, 0), groups=c)
    return F.conv2d(x, kernel.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, r), groups=c)


def gaussian(device, dtype=torch.float64):
    # Built and normalised in float32 like pytorch_ssim.gaussian: SSIM is sensitive to the window sum (1 - 7e-8)
    g = torch.tensor([math.exp(-(x - SSIM_WINDOW // 2) ** 2 / (2 * SSIM_SIGMA ** 2)) for x in range(SSIM_WINDOW)],
                     dtype=torch.float32)
    return (g / g.sum()).to(device, dtype)


def ssim_map(target, pred):
    """pytorch_ssim._ssim map: 11x11 Gaussian (sigma 1.5) per channel, zero padding, C1 = 0.01^2, C2 = 0.03^2."""
    g = gaussian(target.device, target.dtype)
    mu1, mu2 = _filter(target, g), _filter(pred, g)
    s11 = _filter(target * target, g) - mu1 * mu1
    s22 = _filter(pred * pred, g) - mu2 * mu2
    s12 = _filter(target * pred, g) - mu1 * mu2
    return ((2 * mu1 * mu2 + SSIM_C1) * (2 * s12 + SSIM_C2)) / ((mu1 * mu1 + mu2 * mu2 + SSIM_C1) * (s11 + s22 + SSIM_C2))


def ssim_windows(valid):
    """Positions whose 11x11 window covers only valid target pixels. Zero padding beyond the border does not
    disqualify a window, so a fully valid image keeps every position."""
    invalid = (~valid).to(torch.float64)[None, None]
    count = _filter(invalid, torch.ones(SSIM_WINDOW, dtype=torch.float64, device=valid.device))
    return count[0, 0] < 0.5


def spectral_angle(target, pred):
    """Angle in degrees per pixel, as upstream: NaN where either spectrum is all zero."""
    cos = (target * pred).sum(1) / (target * target).sum(1).sqrt() / (pred * pred).sum(1).sqrt()
    return torch.acos(cos.clamp(-1, 1)) * 180 / math.pi


def ndvi(x):
    nir, red = x[config.NIR], x[config.RED]
    den = nir + red
    return (nir - red) / den, den > 0


def score(pred, target, valid, cloudy_px, clear_px):
    """All scores of one image. pred, target: (13, H, W) float64 on [0, 1]. Masks: (H, W) bool.

    Headline METRICS follow UnCRtainTS img_metrics over every pixel and band. Empty selections give NaN."""
    t, p = target[None], pred[None]
    err = p - t
    se, ae = err.square(), err.abs()
    angle = spectral_angle(t, p)
    ssim = ssim_map(t, p)
    s = {"rmse": se.mean().sqrt(), "mae": ae.mean(), "sam": angle.mean(), "ssim": ssim.mean()}
    s["psnr"] = 20 * torch.log10(1 / s["rmse"])

    s["rmse_valid"] = se[:, :, valid].mean().sqrt()
    s["psnr_valid"] = 20 * torch.log10(1 / s["rmse_valid"])
    s["mae_valid"] = ae[:, :, valid].mean()
    s["sam_valid"] = angle[:, valid].mean()
    s["ssim_valid"] = ssim[:, :, ssim_windows(valid)].mean()

    s["mae_cloudy_px"] = ae[:, :, cloudy_px].mean()
    s["mae_clear_px"] = ae[:, :, clear_px].mean()
    (np_, dp), (nt, dt) = ndvi(pred), ndvi(target)
    s["ndvi_mae"] = (np_ - nt).abs()[valid & dp & dt].mean()
    return {k: v.item() for k, v in s.items()}


def _disk(radius):
    return cv2.circle(np.zeros((2 * radius + 1,) * 2, np.uint8), (radius, radius), radius, color=1, thickness=-1)


def cloud_mask(prob):
    """Binary cloud mask behind index.csv coverage, rebuilt from the saved probability (H, W) float32 with
    S2PixelCloudDetector.get_mask_from_prob post-processing (average_over, threshold, dilation_size)."""
    s = config.S2CLOUDLESS
    kernel = _disk(s["average_over"])
    smooth = cv2.filter2D(prob, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT)
    mask = (smooth > s["threshold"]).astype(np.uint8)
    return cv2.dilate(mask, _disk(s["dilation_size"])).astype(bool)


def view(x, k, flip):
    x = torch.rot90(x, k, dims=(-2, -1))
    return x.flip(-1) if flip else x


def unview(x, k, flip):
    if flip:
        x = x.flip(-1)
    return torch.rot90(x, -k, dims=(-2, -1))


@torch.inference_mode()
def predict(model, cloudy, radar, tta=False, bf16=False):
    """Returns (raw, probability, faithful). With tta, each of the eight views gives
    clamp(cloudy + correction, 0, 1) and sigmoid(logits) mapped back to the original orientation;
    raw and probability are their means, and the faithful blend uses those means."""
    x = torch.cat((cloudy, radar), dim=1)
    views = VIEWS if tta else VIEWS[:1]
    raw, prob = torch.zeros_like(cloudy), torch.zeros_like(cloudy[:, :1])
    for k, flip in views:
        with torch.autocast(cloudy.device.type, dtype=torch.bfloat16, enabled=bf16):
            correction, logits = model(view(x, k, flip))
        correction, logits = unview(correction.float(), k, flip), unview(logits.float(), k, flip)
        if correction.shape != cloudy.shape or logits.shape != prob.shape:
            raise ValueError("Expected a correction shaped like cloudy and one cloud logit per pixel")
        raw += (cloudy + correction).clamp(0, 1)
        prob += torch.sigmoid(logits)
    raw /= len(views)
    prob /= len(views)
    return raw, prob, (1 - prob) * cloudy + prob * raw


def load_model(path, device):
    """Rebuild the model saved by train.py in best.pt: UNet(**model_args) with strictly loaded weights."""
    from model import UNet  # only checkpoint runs need model.py

    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not {"model", "model_args"} <= state.keys():
        raise ValueError(f"{path} is not a train.py checkpoint (needs 'model' and 'model_args')")
    if "ema" in state:
        raise ValueError(f"{path} is latest.pt (raw training weights); evaluate best.pt, the selected EMA model")
    model = UNet(**state["model_args"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), state


def season_of(sample_id):
    for s in config.SEASONS:
        if sample_id.startswith(s + "_"):
            return s.split("_", 1)[1]
    raise ValueError(f"id without a season prefix: {sample_id}")


def scene_of(row):
    return row["s1"].rsplit("/", 1)[0]


def coverage_bin(coverage):
    if not 0 <= coverage <= 1:
        raise ValueError(f"coverage outside [0, 1]: {coverage}")
    return COVERAGE_BINS[bisect.bisect_right(COVERAGE_EDGES, coverage)]


def fmt(v):
    if isinstance(v, float):
        return "nan" if math.isnan(v) else ("inf" if v == math.inf else "-inf" if v == -math.inf else f"{v:.10g}")
    return v


def mean(values):
    return math.fsum(values) / len(values) if values else math.nan


def summarize(tables, meta):
    """tables: {method: [row]} with the same ids in every method; rows have id, season, coverage and SCORES.
    Means skip NaN (as upstream avg_img_metrics) and keep inf. paired_* use the images where the metric is
    defined for every method of the run."""
    methods = list(tables)
    by_id = {m: {r["id"]: r for r in rows} for m, rows in tables.items()}
    first = tables[methods[0]]
    if any(set(by_id[m]) != set(by_id[methods[0]]) or len(by_id[m]) != len(tables[m]) for m in methods):
        raise ValueError("every method must score the same unique ids")
    groups = [("all", "all")] + [("season", s) for s in SEASONS] + [("coverage", b) for b in COVERAGE_BINS]
    members = {g: [] for g in groups}
    for r in first:
        for g in (("all", "all"), ("season", r["season"]), ("coverage", coverage_bin(float(r["coverage"])))):
            members[g].append(r["id"])
    out = []
    for (group_by, group), ids in members.items():
        for metric in SCORES:
            paired = [i for i in ids if all(not math.isnan(by_id[m][i][metric]) for m in methods)]
            for m in methods:
                values = [by_id[m][i][metric] for i in ids]
                defined = [v for v in values if not math.isnan(v)]
                out.append(dict(method=m, group_by=group_by, group=group, metric=metric, mean=mean(defined),
                                n=len(defined), n_nan=len(values) - len(defined),
                                n_inf=sum(math.isinf(v) for v in defined), n_images=len(ids),
                                paired_mean=mean([by_id[m][i][metric] for i in paired]), paired_n=len(paired),
                                **meta))
    return out


class PartialCSV:
    """Write to <name>.partial until the evaluator commits the finished files."""

    def __init__(self, path, fields, stack):
        self.path, self.temp = path, path.with_name(path.name + ".partial")
        file = stack.enter_context(self.temp.open("w", newline=""))
        self.writer = csv.DictWriter(file, fields)
        self.writer.writeheader()

    def write(self, row):
        self.writer.writerow({k: fmt(v) for k, v in row.items()})

    def commit(self):
        self.temp.replace(self.path)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split_counts(index):
    images, scenes = {}, {}
    with open(index, newline="") as f:
        for r in csv.DictReader(f):
            images[r["split"]] = images.get(r["split"], 0) + 1
            scenes.setdefault(r["split"], set()).add(scene_of(r))
    return {s: (images.get(s, 0), len(scenes.get(s, ()))) for s in ("train", "val", "test")}


def print_split_counts(index):
    for split, (n, scenes) in split_counts(index).items():
        print(f"{split}: {n} images, {scenes} scenes (official {len(config.SPLITS[split])} scenes)")


def run_metadata(args, ds, n_split, state):
    scenes = {scene_of(r) for r in ds.rows}
    n = len(ds.rows)
    run_kind = "development"
    if args.split == "test":
        problems = []
        expected = config.SPLITS["test"]
        missing = sorted(expected - scenes)
        extra = sorted(scenes - expected)
        if n != TEST_PATCHES:
            problems.append(f"{n} images, paper has {TEST_PATCHES}")
        if missing:
            problems.append(f"{len(expected) - len(missing)} of {len(expected)} test scenes, missing {' '.join(missing)}")
        if extra:
            problems.append(f"unexpected scenes: {' '.join(extra)}")
        if args.limit is None:
            run_kind = "needs_review" if problems else "final"
        check = "MISMATCH: " + "; ".join(problems) if problems else f"ok: {n} images, {len(scenes)} scenes"
    else:
        check = f"{args.split} split, not the benchmark"
    return dict(
        run_kind=run_kind, benchmark_check=check, split=args.split, n_split=n_split,
        limit="" if args.limit is None else args.limit, n_evaluated=n, n_scenes=len(scenes),
        index=str(args.index), index_sha256=sha256(args.index),
        checkpoint=str(args.checkpoint or ""), checkpoint_sha256=sha256(args.checkpoint) if args.checkpoint else "",
        checkpoint_step=state.get("step", "") if state else "",
        checkpoint_val_psnr=state.get("val_psnr", "") if state else "",
        model_args=json.dumps(state["model_args"], sort_keys=True) if state else "",
        tta=("8 (flips x rot90; mean of per-view clamped raw and per-view sigmoid)" if args.tta else "none")
        if args.checkpoint else "n/a",
        precision=("bf16 autocast" if args.bf16 else "fp32") if args.checkpoint else "n/a",
        metric_revision=METRIC_REVISION, upstream_metrics=UPSTREAM,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def save_examples(path, ds, model, scores, device, args):
    from matplotlib.figure import Figure

    # Show a typical coverage in each populated bin, then the three lowest raw PSNRs
    groups = {name: [] for name in COVERAGE_BINS}
    for row in sorted(scores, key=lambda row: float(row["coverage"])):
        groups[coverage_bin(float(row["coverage"]))].append(row)
    examples = [(name, rows[len(rows) // 2]) for name, rows in groups.items() if rows]
    ranked = sorted((row for row in scores if not math.isnan(row["psnr"])), key=lambda row: row["psnr"])
    examples += [("Lowest PSNR", row) for row in ranked[:3]]

    titles = ("Radar VV", "Cloudy", "Raw", "Cloud-weighted", "Clear target", "s2cloudless", "Predicted cloud")
    figure = Figure(figsize=(14, 2.5 * len(examples)), layout="constrained")
    grid = figure.add_gridspec(2 * len(examples), len(titles), height_ratios=[1, 0.12] * len(examples))
    positions = {row["id"]: i for i, row in enumerate(ds.rows)}
    for i, (label, row) in enumerate(examples):
        panels = [figure.add_subplot(grid[2 * i, j]) for j in range(len(titles))]
        sample = ds[positions[row["id"]]]
        cloudy, radar = sample["cloudy"][None].to(device), sample["radar"][None].to(device)
        raw, prob, blend = predict(model, cloudy, radar, args.tta, args.bf16)
        panels[0].imshow(sample["radar"][0].numpy(), cmap="gray", vmin=0, vmax=1)
        for ax, image in zip(panels[1:5], (sample["cloudy"], raw[0], blend[0], sample["clear"])):
            rgb = image[config.RGB].cpu().permute(1, 2, 0).clamp(0, 0.3) / 0.3
            ax.imshow(rgb.numpy())
        panels[5].imshow(sample["cloud_prob"][0].numpy(), cmap="gray", vmin=0, vmax=1)
        panels[6].imshow(prob[0, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        for ax, title in zip(panels, titles):
            ax.set_title(title)
            ax.set_axis_off()
        caption = f"{label} | {row['id']} | {float(row['coverage']):.0%} cloud | {row['psnr']:.2f} dB"
        caption_ax = figure.add_subplot(grid[2 * i + 1, :])
        caption_ax.set_axis_off()
        caption_ax.text(0, 0.5, caption, va="center", fontsize=9)
    figure.savefig(path, format="png", dpi=125)


def evaluate(args):
    ds = SEN12MSCR(args.index, args.root, args.split)
    n_split = len(ds)
    if not n_split:
        print(f"No {args.split} images in {args.index}. Available:")
        print_split_counts(args.index)
        raise SystemExit(2)
    if args.limit is not None:
        ds.rows = ds.rows[:args.limit]
    rows = {r["id"]: r for r in ds.rows}
    if len(rows) != len(ds.rows):
        raise ValueError("index.csv has duplicate ids in this split")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, state = load_model(args.checkpoint, device) if args.checkpoint else (None, None)
    meta = run_metadata(args, ds, n_split, state)
    if meta["run_kind"] == "development":
        print(f"DEVELOPMENT RUN: split={args.split}, {len(ds.rows)} of {n_split} images")
    if meta["benchmark_check"].startswith("MISMATCH"):
        print(f"WARNING: {meta['benchmark_check']}. Investigate before comparing with published numbers.")

    args.out.mkdir(parents=True, exist_ok=True)
    existing = [args.out / name for name in (*OUTPUTS, EXAMPLES) if (args.out / name).exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"{args.out} already has {', '.join(p.name for p in existing)}; use a new --out or --overwrite")

    model_path = args.out / OUTPUTS[1]
    examples_path = args.out / EXAMPLES
    examples_temp = examples_path.with_suffix(".partial")
    include_examples = model is not None and getattr(args, "examples", False)
    tables = {"baseline": []} | ({"raw": [], "faithful": []} if model else {})
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    with ExitStack() as stack, torch.inference_mode():
        baseline_csv = PartialCSV(args.out / OUTPUTS[0], BASELINE_FIELDS, stack)
        model_csv = PartialCSV(model_path, MODEL_FIELDS, stack) if model else None
        for batch in tqdm(loader, desc="evaluate", unit="batch"):
            cloudy = batch["cloudy"].to(device)
            if model:
                raw, prob, blend = predict(model, cloudy, batch["radar"].to(device), args.tta, args.bf16)
            metric_device = device if device.type != "mps" else torch.device("cpu")  # MPS has no float64
            for i, sid in enumerate(batch["id"]):
                r = rows[sid]
                target = batch["clear"][i].to(metric_device, torch.float64)
                inp = cloudy[i].to(metric_device, torch.float64)
                valid = batch["valid"][i, 0].to(metric_device)
                observed = inp.ne(0).any(0)
                cloud = torch.from_numpy(cloud_mask(batch["cloud_prob"][i, 0].numpy())).to(metric_device)
                cloudy_px, clear_px = valid & observed & cloud, valid & observed & ~cloud
                info = dict(id=sid, split=r["split"], season=season_of(sid), coverage=r["coverage"])
                extra = dict(n_valid_px=int(valid.sum()), n_cloudy_px=int(cloudy_px.sum()),
                             n_clear_px=int(clear_px.sum()), cloudy_px_frac=cloud.double().mean().item(),
                             scene=scene_of(r))
                base = score(inp, target, valid, cloudy_px, clear_px)
                baseline_csv.write(info | base | extra)
                tables["baseline"].append(info | base)
                if model:
                    s_raw = score(raw[i].to(metric_device, torch.float64), target, valid, cloudy_px, clear_px)
                    s_f = score(blend[i].to(metric_device, torch.float64), target, valid, cloudy_px, clear_px)
                    model_csv.write(info | s_raw | {f"{k}_f": v for k, v in s_f.items()}
                                    | dict(pred_cloud_frac=prob[i].mean().item()) | extra)
                    tables["raw"].append(info | s_raw)
                    tables["faithful"].append(info | s_f)

        summary = PartialCSV(args.out / OUTPUTS[2], SUMMARY_FIELDS, stack)
        for row in summarize(tables, meta):
            summary.write(row)
        if include_examples:
            save_examples(examples_temp, ds, model, tables["raw"], device, args)

    baseline_csv.commit()
    if model_csv:
        model_csv.commit()
    if model_csv is None and args.overwrite:
        model_path.unlink(missing_ok=True)
    if include_examples:
        examples_temp.replace(examples_path)
    elif args.overwrite:
        examples_path.unlink(missing_ok=True)
    summary.commit()

    print(f"{meta['run_kind']} run, {len(ds.rows)} images, {meta['n_scenes']} scenes: {meta['benchmark_check']}")
    for m, table in tables.items():
        means = {k: mean([r[k] for r in table if not math.isnan(r[k])]) for k in METRICS}
        print(f"  {m:9s} " + "  ".join(f"{k}={v:.4f}" for k, v in means.items()))
    print(f"Wrote {', '.join(str(args.out / n) for n in OUTPUTS if (args.out / n).exists())}")
    if include_examples:
        print(f"Wrote {examples_path}")
    return tables, meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True, help="index.csv from scripts/build_index.py")
    parser.add_argument("--root", type=Path, help="folder with the raw ROIs* folders")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out", type=Path, help="output folder for the CSVs")
    parser.add_argument("--checkpoint", type=Path, help="best.pt from train.py (needs model.py); omit for the baseline only")
    parser.add_argument("--tta", action="store_true", help="average the model over eight flips and rotations")
    parser.add_argument("--bf16", action="store_true", help="run the model under bf16 autocast (as train.py on CUDA)")
    parser.add_argument("--examples", action="store_true", help="save an example and failure sheet as examples.png")
    parser.add_argument("--limit", type=int, help="first N images of the split (development runs)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", help="default: cuda if available, else cpu")
    parser.add_argument("--overwrite", action="store_true", help="replace the outputs of an earlier run in --out")
    parser.add_argument("--list-splits", action="store_true", help="print images and scenes per split and exit")
    args = parser.parse_args(argv)
    if args.list_splits:
        print_split_counts(args.index)
        return None
    if args.root is None or args.out is None:
        parser.error("--root and --out are required unless --list-splits")
    if args.batch_size < 1 or args.workers < 0 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive, workers nonnegative")
    if (args.tta or args.bf16 or args.examples) and not args.checkpoint:
        parser.error("--tta, --bf16 and --examples need --checkpoint")
    return evaluate(args)


if __name__ == "__main__":
    main()
