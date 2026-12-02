"""Collect the report numbers for one run into results.json. See results.md.

    uv run python scripts/results.py --run results/run1

Reads <run>/test/summary.csv, the two per-image CSVs, <run>/log.csv and
<run>/eval/epoch_*/summary.csv. Writes <run>/results.json (or --out) and the
report tables as tables.md next to it.
Epochs are reported 1-based (log.csv stores them 0-based).
"""

import argparse
import csv
import json
import math
from pathlib import Path

METHODS = {"baseline": "cloudy input", "raw": "raw reconstruction", "faithful": "cloud-weighted reconstruction"}
METRICS = ["psnr", "ssim", "mae", "sam"]
DIAGNOSTICS = ["mae_cloudy_px", "mae_clear_px", "ndvi_mae"]
BENCHMARK_URL = "https://patricktum.github.io/cloud_removal/sen12mscr/"
# (method, MAE, SAM, PSNR, SSIM) from the benchmark page, copied in results.md
PUBLISHED = [
    ("McGAN (Enomoto et al., 2017)", 0.048, 15.676, 25.14, 0.744),
    ("SAR-Opt-cGAN (Grohnfeldt et al., 2018)", 0.043, 15.494, 25.59, 0.764),
    ("SAR2OPT (Bermudez et al., 2018)", 0.042, 14.788, 25.87, 0.793),
    ("SpA GAN (Pan, 2020)", 0.045, 18.085, 24.78, 0.754),
    ("Simulation-Fusion GAN (Gao et al., 2020)", 0.045, 16.633, 24.73, 0.701),
    ("DSen2-CR (Meraner et al., 2020)", 0.031, 9.472, 27.76, 0.874),
    ("GLF-CR (Xu et al., 2022)", 0.028, 8.981, 28.64, 0.885),
    ("UnCRtainTS L2 (Ebel et al., 2023)", 0.027, 8.320, 28.90, 0.880),
    ("ACA-Net (Huang et al., 2024)", 0.025, 7.770, 29.78, 0.896),
    ("DiffCR (Zou et al., 2024)", 0.019, 5.821, 31.77, 0.902),
    ("EMRDM (Liu et al., 2025)", 0.018, 5.267, 32.14, 0.924),
    ("ECRformer-Light (Zhang et al., 2026)", 0.018, 5.026, 32.75, 0.920),
    ("ECRformer (Zhang et al., 2026)", 0.016, 4.693, 33.37, 0.932),
]


def num(value):
    """CSV string -> float, or None when empty/NaN/inf (keeps the JSON strict)."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summary_table(rows):
    """{(method, group_by, group, metric): row}"""
    return {(r["method"], r["group_by"], r["group"], r["metric"]): r for r in rows}


def groups(table, group_by):
    seen = []
    for (_, by, group, _) in table:
        if by == group_by and group not in seen:
            seen.append(group)
    return seen


def group_block(table, group_by, group):
    """Paired means for every method, the shared patch count and the raw PSNR gain."""
    block = {"group": group}
    counts = set()
    for method in METHODS:
        block[method] = {}
        for metric in METRICS:
            r = table[(method, group_by, group, metric)]
            block[method][metric] = num(r["paired_mean"])
            counts.add(int(r["paired_n"]))
    if len(counts) != 1:
        raise ValueError(f"paired_n differs across methods/metrics in {group_by}={group}: {counts}")
    block["n"] = counts.pop()
    block["psnr_gain_db"] = block["raw"]["psnr"] - block["baseline"]["psnr"]
    return block


def per_image(run):
    base = {r["id"]: r for r in read(run / "test/baseline_per_image.csv")}
    model = read(run / "test/model_per_image.csv")
    if set(base) != {r["id"] for r in model}:
        raise ValueError("baseline and model per-image CSVs cover different ids")
    better = worse = same = undefined = 0
    scored = []
    for r in model:
        raw, cloudy = num(r["psnr"]), num(base[r["id"]]["psnr"])
        if raw is None or cloudy is None:
            undefined += 1
            continue
        better += raw > cloudy
        worse += raw < cloudy
        same += raw == cloudy
        scored.append((raw, r))
    lowest = []
    for raw, r in sorted(scored, key=lambda x: x[0])[:3]:
        b = base[r["id"]]
        lowest.append({"id": r["id"], "scene": r["scene"], "season": r["season"], "coverage": num(r["coverage"]),
                       "raw": {m: num(r[m]) for m in METRICS},
                       "baseline": {m: num(b[m]) for m in METRICS}})
    return {"raw_psnr_improved": better, "raw_psnr_regressed": worse, "raw_psnr_unchanged": same,
            "raw_psnr_undefined": undefined, "n": len(model)}, lowest


def checkpoints(run, selected_step):
    vals = [r for r in read(run / "log.csv") if r["kind"] == "val"]
    by_step = {int(r["step"]): r for r in vals}
    if selected_step not in by_step:
        raise ValueError(f"checkpoint step {selected_step} has no validation row in log.csv")
    best = max(vals, key=lambda r: float(r["val_psnr"]))
    if int(best["step"]) != selected_step:
        raise ValueError(f"best validation step {best['step']} != test checkpoint step {selected_step}")

    summaries = [run / "test/summary.csv", *sorted(run.glob("eval/epoch_*/summary.csv"))]
    evaluated = []
    for path in summaries:
        table = summary_table(read(path))
        step = int(next(iter(table.values()))["checkpoint_step"])
        if step not in by_step:
            raise ValueError(f"{path}: step {step} not in log.csv")
        evaluated.append({"epoch": int(by_step[step]["epoch"]) + 1, "step": step,
                          "val_psnr": num(by_step[step]["val_psnr"]),
                          "selected": step == selected_step, "source": str(path.relative_to(run)),
                          "raw_test": {m: num(table[("raw", "all", "all", m)]["paired_mean"]) for m in METRICS}})
    evaluated.sort(key=lambda e: e["epoch"])
    return {"selected_epoch": int(best["epoch"]) + 1, "selected_step": selected_step,
            "selected_val_psnr": num(best["val_psnr"]), "n_epochs": len(vals), "evaluated": evaluated}


def build(run):
    table = summary_table(read(run / "test/summary.csv"))
    meta = next(iter(table.values()))
    image_counts, lowest = per_image(run)
    return {
        "run": str(run),
        "methods": METHODS,
        "test": {"n_images": int(meta["n_evaluated"]), "n_scenes": int(meta["n_scenes"]),
                 "run_kind": meta["run_kind"], "benchmark_check": meta["benchmark_check"], "tta": meta["tta"]},
        "overall": group_block(table, "all", "all"),
        "by_coverage": [group_block(table, "coverage", g) for g in groups(table, "coverage")],
        "by_season": [group_block(table, "season", g) for g in groups(table, "season")],
        "diagnostics": {
            "overall": {method: {d: num(table[(method, "all", "all", d)]["paired_mean"]) for d in DIAGNOSTICS}
                        for method in METHODS},
            "per_image": image_counts,
            "lowest_raw_psnr": lowest,
        },
        "checkpoints": checkpoints(run, int(meta["checkpoint_step"])),
        "published": {
            "source": BENCHMARK_URL,
            "note": "Reference values only: different loaders, dataset version and protocol, not a like-for-like "
                    "comparison. Proposal goals: beat Simulation-Fusion GAN, reach DSen2-CR.",
            "rows": [dict(method=m, mae=mae, sam=sam, psnr=psnr, ssim=ssim) for m, mae, sam, psnr, ssim in PUBLISHED],
        },
    }


def markdown(results):
    """Report tables (main, coverage, season, diagnostics, checkpoints) as Markdown."""
    names = results["methods"]
    fmt = {"psnr": "{:.2f}", "ssim": "{:.3f}", "mae": "{:.4f}", "sam": "{:.2f}"}
    head = "| PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | SAM (°) ↓ |"

    def cells(scores):
        return " | ".join(fmt[m].format(scores[m]) for m in METRICS)

    test = results["test"]
    out = [f"## Main results (test, {test['n_images']:,} patches, {test['n_scenes']} scenes, 8-view TTA)", "",
           f"| Method {head}", "|---|---|---|---|---|"]
    for method in ["raw", "faithful", "baseline"]:
        out.append(f"| Ours: {names[method]} | {cells(results['overall'][method])} |")
    pub = results["published"]
    for r in pub["rows"]:
        out.append(f"| {r['method']}* | {r['psnr']:.2f} | {r['ssim']:.3f} | {r['mae']:.3f} | {r['sam']:.2f} |")
    out += ["", f"\\* Published on the [benchmark]({pub['source']}). {pub['note']}", ""]

    for title, key, label in [("By cloud coverage", "by_coverage", "Coverage"), ("By season", "by_season", "Season")]:
        out += [f"## {title} (PSNR dB / SSIM)", "",
                f"| {label} | n | Cloudy input | Raw | Cloud-weighted | Raw gain (dB) |", "|---|---|---|---|---|---|"]
        for b in results[key]:
            ps = [f"{b[m]['psnr']:.2f} / {b[m]['ssim']:.3f}" for m in ["baseline", "raw", "faithful"]]
            out.append(f"| {b['group']} | {b['n']:,} | {' | '.join(ps)} | +{b['psnr_gain_db']:.2f} |")
        out.append("")

    d = results["diagnostics"]
    out += ["## Diagnostics", "", "| Output | MAE cloudy px | MAE clear px | NDVI MAE |", "|---|---|---|---|"]
    for method in ["baseline", "raw", "faithful"]:
        s = d["overall"][method]
        out.append(f"| {names[method].capitalize()} | {s['mae_cloudy_px']:.4f} | {s['mae_clear_px']:.4f} | {s['ndvi_mae']:.4f} |")
    p = d["per_image"]
    out += ["", f"Raw PSNR beats the cloudy input on {p['raw_psnr_improved']:,} of {p['n']:,} patches "
                f"and is worse on {p['raw_psnr_regressed']:,}.", "",
            "| Lowest raw PSNR | Coverage | Raw PSNR | Cloudy PSNR |", "|---|---|---|---|"]
    for r in d["lowest_raw_psnr"]:
        out.append(f"| {r['id']} | {r['coverage']:.0%} | {r['raw']['psnr']:.2f} | {r['baseline']['psnr']:.2f} |")

    c = results["checkpoints"]
    out += ["", "## Checkpoints (raw output, test)", "",
            f"| Epoch | Val PSNR (dB) {head}", "|---|---|---|---|---|---|"]
    for e in c["evaluated"]:
        tag = " (selected)" if e["selected"] else ""
        out.append(f"| {e['epoch']}{tag} | {e['val_psnr']:.2f} | {cells(e['raw_test'])} |")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=Path("results/run1"))
    parser.add_argument("--out", type=Path, help="default: <run>/results.json")
    args = parser.parse_args()
    out = args.out or args.run / "results.json"
    results = build(args.run)
    out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    out.with_name("tables.md").write_text(markdown(results))
    o = results["overall"]
    print(f"wrote {out}: raw {o['raw']['psnr']:.2f} dB vs cloudy {o['baseline']['psnr']:.2f} dB "
          f"(+{o['psnr_gain_db']:.2f}) on {o['n']} patches; selected epoch {results['checkpoints']['selected_epoch']}")


if __name__ == "__main__":
    main()
