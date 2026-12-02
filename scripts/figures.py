"""Report figures for one run, from results.json (scripts/results.py) and log.csv. See results.md.

    uv run python scripts/figures.py --run results/run1

Writes <run>/training.png and <run>/psnr_by_coverage.png (or into --out).
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Default categorical slots 1-3, validated all-pairs on the light surface.
# Aqua is under 3:1 contrast, so every series is also direct-labelled and has its own marker.
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {"raw": ("#2a78d6", "o"), "faithful": ("#eb6834", "s"), "baseline": ("#1baf7a", "^")}
SMOOTH = 20  # logged train rows per rolling-mean window (one row every 100 steps)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "lines.linewidth": 2,
})


def rolling(y, n):
    """Trailing mean; the first n-1 points average what is available."""
    c = np.cumsum(np.insert(y, 0, 0.0))
    idx = np.arange(1, len(y) + 1)
    lo = np.maximum(idx - n, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def training(run, results, out):
    rows = list(csv.DictReader(open(run / "log.csv", newline="")))
    train = [r for r in rows if r["kind"] == "train"]
    val = [r for r in rows if r["kind"] == "val"]
    th = np.array([float(r["hours"]) for r in train])
    vh = np.array([float(r["hours"]) for r in val])
    vp = np.array([float(r["val_psnr"]) for r in val])
    sel = results["checkpoints"]
    i = next(k for k, r in enumerate(val) if int(r["step"]) == sel["selected_step"])

    fig, axes = plt.subplots(3, 1, figsize=(7.5, 7.5), sharex=True, constrained_layout=True)
    blue = STYLE["raw"][0]
    for ax, key, label in [(axes[0], "l1", "Training L1"), (axes[1], "bce", "Training cloud BCE")]:
        y = np.array([float(r[key]) for r in train])
        ax.plot(th, y, color=blue, alpha=0.18, linewidth=1)
        ax.plot(th, rolling(y, SMOOTH), color=blue)
        ax.set_title(f"{label}  (faint: logged every 100 steps; solid: mean of {SMOOTH})", loc="left", fontsize=10)
    ax = axes[2]
    ax.plot(vh, vp, color=blue, marker="o", markersize=4)
    ax.plot(vh[i], vp[i], marker="o", markersize=10, color=blue, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.annotate(f"selected: epoch {sel['selected_epoch']}, {vp[i]:.2f} dB", (vh[i], vp[i]),
                xytext=(vh[i] + 1.5, vp.min() + 0.35 * (vp.max() - vp.min())), color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=1))
    ax.set_title("Validation PSNR (EMA weights, dB)", loc="left", fontsize=10)
    ax.set_xlabel("Training hours (excluding validation)")
    fig.savefig(out / "training.png", dpi=200)
    plt.close(fig)


def psnr_by_coverage(results, out):
    bins = results["by_coverage"]
    x = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    ends = {}
    for method, name in results["methods"].items():
        color, marker = STYLE[method]
        y = [b[method]["psnr"] for b in bins]
        ax.plot(x, y, color=color, marker=marker, markersize=8, label=name.capitalize())
        ends[method] = y[-1]
    # Direct end labels, nudged apart in points when the lines finish close together
    order = sorted(ends, key=ends.get, reverse=True)
    for k, method in enumerate(order):
        nudge = 0
        if k and ends[order[k - 1]] - ends[method] < 1.0:
            nudge = -9
        if k + 1 < len(order) and ends[method] - ends[order[k + 1]] < 1.0:
            nudge = 9
        ax.annotate(results["methods"][method].split()[0], (x[-1], ends[method]), xytext=(12, nudge),
                    textcoords="offset points", va="center", color=INK)
    ax.set_xticks(x, [f"{b['group']}\nn = {b['n']:,}" for b in bins])
    ax.set_xlim(-0.3, len(bins) - 1 + 0.8)  # room for the direct labels
    ax.set_xlabel("Cloud coverage (s2cloudless)")
    ax.set_ylabel("Mean PSNR (dB)")
    ax.set_title("Test PSNR by cloud coverage", loc="left")
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(out / "psnr_by_coverage.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=Path("results/run1"))
    parser.add_argument("--results", type=Path, help="default: <run>/results.json")
    parser.add_argument("--out", type=Path, help="default: <run>")
    args = parser.parse_args()
    results = json.loads((args.results or args.run / "results.json").read_text())
    out = args.out or args.run
    out.mkdir(parents=True, exist_ok=True)
    training(args.run, results, out)
    psnr_by_coverage(results, out)
    print(f"wrote {out / 'training.png'} and {out / 'psnr_by_coverage.png'}")


if __name__ == "__main__":
    main()
