"""Train UNcloud. model.UNet()(x) returns (13-band correction, 1-channel cloud logits).

    python train.py --root data/raw --index data/derived/index.csv --out /volume/run1 --final-eval
    python train.py --root data/raw --index data/derived/index.csv --out /volume/run1 --final-eval --resume

Put --out on persistent storage. best.pt contains the selected EMA model's state_dict
under "model" and the UNet keyword arguments under "model_args" (rebuild with UNet(**model_args)).
latest.pt resumes training at the next sample in the shuffled epoch. log.csv has one row
every 100 steps ("train") and one per validation ("val").
"""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from dataset import SEN12MSCR


def forward_pass(model, batch, device):
    cloudy = batch["cloudy"].to(device, non_blocking=True)
    radar = batch["radar"].to(device, non_blocking=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        correction, logits = model(torch.cat((cloudy, radar), dim=1))
    if correction.shape != cloudy.shape or logits.shape != cloudy[:, :1].shape:
        raise ValueError("Expected a correction shaped like cloudy and one cloud logit per pixel")
    return cloudy + correction.float(), logits.float(), cloudy


def losses(reconstruction, logits, cloudy, batch):
    device = cloudy.device
    clear = batch["clear"].to(device, non_blocking=True)
    valid = batch["valid"].to(device, non_blocking=True)
    error = (reconstruction - clear).abs()
    l1 = (error * valid).sum() / (valid.sum() * clear.shape[1]).clamp_min(1)

    labels = batch["cloud_prob"].to(device, non_blocking=True)
    observed = cloudy.ne(0).any(dim=1, keepdim=True)
    per_pixel = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    bce = (per_pixel * observed).sum() / observed.sum().clamp_min(1)
    return l1, bce


@torch.inference_mode()
def validation_psnr(model, loader, device):
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=device)
    for batch in loader:
        reconstruction, _, _ = forward_pass(model, batch, device)
        clear = batch["clear"].to(device, non_blocking=True)
        mse = (reconstruction.clamp(0, 1) - clear).square().mean(dim=(1, 2, 3))
        # Cap perfect matches at 120 dB so one blank/perfect patch cannot fix the mean at infinity
        total += (-10 * mse.clamp_min(1e-12).log10()).sum(dtype=torch.float64)
    return total.item() / len(loader.dataset)


def learning_rate(elapsed, budget):
    """Warm up over the first 1% of training time, then cosine-decay to zero."""
    fraction = min(elapsed / budget, 1.0)
    if fraction < 0.01:
        return 2e-4 * (0.01 + 0.99 * fraction / 0.01)
    return 2e-4 * (1 + math.cos(math.pi * (fraction - 0.01) / 0.99)) / 2


LOG_FIELDS = ["kind", "epoch", "step", "hours", "l1", "bce", "lr", "patches_per_s", "val_psnr"]


def log_row(path, **row):
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, LOG_FIELDS)
        if f.tell() == 0:
            w.writeheader()
        w.writerow(row)


def restore_log(path, checkpoint):
    """On resume, drop rows written after the checkpoint (they are logged again) and partial rows"""
    if not path.exists():
        return
    with path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if None not in r and None not in r.values() and int(r["step"]) <= checkpoint["step"]
                and (r["kind"] == "train" or int(r["epoch"]) < checkpoint["epoch"])]
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, LOG_FIELDS)
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def atomic_save(state, path):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def save_run_info(args, device, batch_size, budget):
    path = args.out / "run.json"
    if args.resume and path.exists():
        return
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    snapshot = args.out / "index.snapshot.csv"
    shutil.copyfile(args.index, snapshot.with_suffix(".tmp"))
    snapshot.with_suffix(".tmp").replace(snapshot)
    info = dict(command=sys.argv, git_commit=revision, torch_version=torch.__version__,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                root=str(args.root.resolve()), index=str(args.index.resolve()), hours=budget / 3600,
                batch_size=batch_size, workers=args.workers, model_args=args.model_args)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(info, indent=2) + "\n")
    temp.replace(path)


def train(model, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = SEN12MSCR(args.index, args.root, "train", augment=True)
    val_set = SEN12MSCR(args.index, args.root, "val")
    if not len(train_set) or not len(val_set):
        raise ValueError("The index must contain training and validation samples")

    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / "latest.pt"
    best = args.out / "best.pt"
    log = args.out / "log.csv"
    model_args = getattr(args, "model_args", {})
    if not args.resume and any(path.exists() for path in (latest, best, log)):
        raise ValueError("This run already has a log or checkpoints. Use a new --out or resume latest.pt.")

    model = model.to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    with args.index.open("rb") as index_file:
        index_hash = hashlib.file_digest(index_file, "sha256").hexdigest()
    epoch, offset, step = 0, 0, 0
    elapsed, best_score = 0.0, -math.inf
    budget = args.hours * 3600
    batch_size = args.batch_size
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["index_hash"] != index_hash:
            raise ValueError("The index changed since the checkpoint")
        if state["model_args"] != model_args:
            raise ValueError(f"The checkpoint was trained with --model-args {json.dumps(state['model_args'])}")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        epoch, offset, step = state["epoch"], state["next_sample"], state["step"]
        elapsed, budget = state["elapsed_seconds"], state["budget_seconds"]
        batch_size = state["batch_size"]
        restore_log(log, state)
        del state
        if best.exists():
            best_score = torch.load(best, map_location="cpu", weights_only=True)["val_psnr"]

    if getattr(args, "final_eval", False):
        save_run_info(args, device, batch_size, budget)

    def save_latest():
        atomic_save(dict(model=model.state_dict(), ema=ema.state_dict(),
                         optimizer=optimizer.state_dict(), epoch=epoch, next_sample=offset,
                         step=step, elapsed_seconds=elapsed, budget_seconds=budget,
                         batch_size=batch_size, index_hash=index_hash, model_args=model_args), latest)

    loader_args = dict(batch_size=batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    validation = DataLoader(val_set, **loader_args)
    last_save = time.monotonic()
    while elapsed < budget or offset:
        # Recreate the epoch order on resume and skip committed samples before reading TIFFs
        generator = torch.Generator().manual_seed(epoch)
        order = torch.randperm(len(train_set), generator=generator)[offset:].tolist()
        model.train()
        started = time.monotonic()
        previous_elapsed = elapsed
        initial_offset = offset
        if elapsed < budget:
            for batch in DataLoader(train_set, sampler=order, **loader_args):
                lr = learning_rate(elapsed, budget)
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                reconstruction, logits, cloudy = forward_pass(model, batch, device)
                if step == 0 and not torch.equal(reconstruction, cloudy):
                    raise ValueError("The initial correction should be zero. Check the model's correction head")
                l1, bce = losses(reconstruction, logits, cloudy, batch)
                (l1 + 0.01 * bce).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                ema.update_parameters(model)
                step += 1
                offset += len(cloudy)
                elapsed = previous_elapsed + time.monotonic() - started
                if step == 1 or step % 100 == 0:
                    speed = (offset - initial_offset) / (elapsed - previous_elapsed)
                    print(f"step={step} l1={l1.item():.5f} bce={bce.item():.5f} "
                          f"lr={lr:.3g} patches/s={speed:.1f}", flush=True)
                    log_row(log, kind="train", epoch=epoch, step=step, hours=f"{elapsed / 3600:.4f}",
                            l1=f"{l1.item():.6f}", bce=f"{bce.item():.6f}", lr=f"{lr:.4g}",
                            patches_per_s=f"{speed:.1f}")
                if time.monotonic() - last_save >= 1800 or elapsed >= budget:
                    save_latest()
                    last_save = time.monotonic()
                if elapsed >= budget:
                    break

        score = validation_psnr(ema, validation, device)
        print(f"epoch={epoch + 1} samples={offset}/{len(train_set)} step={step} val_psnr={score:.4f}", flush=True)
        log_row(log, kind="val", epoch=epoch, step=step, hours=f"{elapsed / 3600:.4f}", val_psnr=f"{score:.4f}")
        if score > best_score:
            atomic_save(dict(model=ema.module.state_dict(), model_args=model_args, val_psnr=score, step=step), best)
            best_score = score
        epoch += 1
        offset = 0
        save_latest()
        last_save = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="checkpoint directory on persistent storage")
    parser.add_argument("--hours", type=float, default=18, help="training hours excluding validation")
    parser.add_argument("--batch-size", type=int, default=8, help="patches per training batch (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="continue latest.pt with its saved budget and batch size")
    parser.add_argument("--final-eval", action="store_true", help="score best.pt on the test split and save examples under --out")
    parser.add_argument("--model-args", type=json.loads, default={},
                        help='UNet keyword arguments as JSON, e.g. \'{"widths": [32, 64, 128, 256, 256]}\' (saved in the checkpoints)')
    args = parser.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0 or args.batch_size < 1 or args.workers < 0:
        parser.error("hours and batch size must be positive, and workers must be nonnegative")

    if args.final_eval:
        from evaluate import TEST_PATCHES, main as evaluate_test, split_counts

        n_test, n_scenes = split_counts(args.index)["test"]
        if n_test == 0:
            parser.error("--final-eval needs test samples in the index")
        print(f"Test split: {n_test} images, {n_scenes} scenes (expected {TEST_PATCHES} images, 10 scenes)", flush=True)

    try:
        from model import UNet
    except ModuleNotFoundError as exc:
        if exc.name != "model":
            raise
        parser.exit(2, "Training needs model.py with UNet() returning (correction, cloud_logits)\n")
    train(UNet(**args.model_args), args)
    if args.final_eval:
        evaluate_test([
            "--root", str(args.root), "--index", str(args.index), "--out", str(args.out / "test"),
            "--checkpoint", str(args.out / "best.pt"), "--tta", "--examples", "--overwrite",
            "--batch-size", str(min(args.batch_size, 8)), "--workers", str(args.workers),
        ])


if __name__ == "__main__":
    main()
