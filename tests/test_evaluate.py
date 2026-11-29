"""Tests of evaluate.py on small synthetic GeoTIFF datasets with known errors, cloud maps and coverage.

The upstream comparison needs: uv run python scripts/fetch_upstream_metrics.py
"""

import csv
import hashlib
import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

import config
import evaluate as ev

REPO = Path(__file__).resolve().parents[1]
P = 32
INDEX_FIELDS = ["id", "split", "s1", "s2", "s2_cloudy", "mask", "coverage", "invalid_s1", "invalid_s2",
                "invalid_s2_cloudy", "anyzero_s2", "anyzero_s2_cloudy"]
REQUIRED_BASELINE = ["id", "split", "season", "coverage", "psnr", "ssim", "sam", "mae", "rmse",
                     "mae_cloudy_px", "mae_clear_px", "ndvi_mae"]


def write_tif(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=len(arr),
                       dtype=arr.dtype, crs="EPSG:32737", transform=from_origin(0, 8e6, 10, 10)) as f:
        f.write(arr)


def sample(season, scene, patch, split="test", coverage="0.500000", seed=0, error=500, prob=None,
           clear=None, cloudy=None):
    rng = np.random.default_rng(seed)
    if clear is None:
        clear = rng.integers(1000, 8000, (13, P, P), dtype=np.uint16)
    if cloudy is None:
        cloudy = (clear.astype(np.int32) + rng.integers(0, error + 1, clear.shape)).clip(0, 10000).astype(np.uint16)
    if prob is None:
        prob = np.zeros((1, P, P), np.uint8)
        prob[:, :, P // 2:] = 255
    return dict(season=season, scene=scene, patch=patch, split=split, coverage=coverage,
                clear=clear, cloudy=cloudy, prob=prob)


def make_index(tmp, samples):
    root, derived = tmp / "raw", tmp / "derived"
    rows = []
    for s in samples:
        season, n, p = s["season"], s["scene"], s["patch"]
        s1 = f"{season}_s1/s1_{n}/{season}_s1_{n}_p{p}.tif"
        s2 = f"{season}_s2/s2_{n}/{season}_s2_{n}_p{p}.tif"
        s2c = f"{season}_s2_cloudy/s2_cloudy_{n}/{season}_s2_cloudy_{n}_p{p}.tif"
        write_tif(root / s1, np.full((2, P, P), -10, np.float32))
        write_tif(root / s2, s["clear"])
        write_tif(root / s2c, s["cloudy"])
        write_tif(derived / f"masks/{s1}", s["prob"])
        rows.append(dict(id=f"{season}_{n}_p{p}", split=s["split"], s1=s1, s2=s2, s2_cloudy=s2c,
                         mask=f"masks/{s1}", coverage=s["coverage"], invalid_s1="0.000000",
                         invalid_s2=f"{(s['clear'] == 0).all(0).mean():.6f}", invalid_s2_cloudy="0.000000",
                         anyzero_s2="0.000000", anyzero_s2_cloudy="0.000000"))
    derived.mkdir(parents=True, exist_ok=True)
    with open(derived / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return root, derived / "index.csv"


def five_test_images():
    """Four seasons, coverage at the bin edges, one image without cloudy and one without clear pixels."""
    no_cloud, all_cloud = np.zeros((1, P, P), np.uint8), np.full((1, P, P), 255, np.uint8)
    return [
        sample("ROIs1158_spring", 106, 1, coverage="0.000000", seed=1, error=100, prob=no_cloud),
        sample("ROIs1158_spring", 106, 2, coverage="0.200000", seed=2, error=900),
        sample("ROIs1868_summer", 119, 3, coverage="1.000000", seed=3, error=2000, prob=all_cloud),
        sample("ROIs1970_fall", 139, 4, coverage="0.399999", seed=4, error=300),
        sample("ROIs2017_winter", 63, 5, coverage="0.800000", seed=5, error=1500),
    ]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run(root, index, out, *extra):
    return ev.main(["--root", str(root), "--index", str(index), "--out", str(out), "--workers", "0",
                    "--device", "cpu", *map(str, extra)])


def image(seed, lo=0.05, hi=0.95):
    g = torch.Generator().manual_seed(seed)
    return lo + (hi - lo) * torch.rand(13, P, P, generator=g, dtype=torch.float64)


def masks(valid=None, cloud=None, size=P):
    valid = torch.ones(size, size, dtype=torch.bool) if valid is None else valid
    cloud = torch.zeros(size, size, dtype=torch.bool) if cloud is None else cloud
    return valid, valid & cloud, valid & ~cloud


# ---------------------------------------------------------------- metrics


def test_identical_and_constant_error():
    x = image(0, 0.0, 0.75)
    same = ev.score(x, x, *masks())
    assert same["mae"] == 0 and same["rmse"] == 0 and same["psnr"] == math.inf
    assert same["ssim"] == pytest.approx(1, abs=1e-12) and same["sam"] == pytest.approx(0, abs=1e-5)
    shifted = ev.score(x + 0.25, x, *masks())
    assert shifted["mae"] == pytest.approx(0.25, abs=1e-12)
    assert shifted["rmse"] == pytest.approx(0.25, abs=1e-12)
    assert shifted["psnr"] == pytest.approx(20 * math.log10(4), abs=1e-9)
    assert shifted["mae_valid"] == pytest.approx(0.25, abs=1e-12) and shifted["ndvi_mae"] > 0


def test_valid_only_metrics():
    target, pred = image(1), image(2)
    full = ev.score(pred, target, *masks())
    for m in ev.METRICS:  # fully valid: the valid-only columns equal the headline ones
        assert full[f"{m}_valid"] == pytest.approx(full[m], rel=1e-12)

    valid = torch.ones(P, P, dtype=torch.bool)
    valid[10:14, 20:24] = False
    target[:, ~valid] = 0  # invalid target pixels are blank, as in the data
    s = ev.score(pred, target, *masks(valid))
    err = (pred - target)[:, valid]
    assert s["mae_valid"] == pytest.approx(err.abs().mean().item(), rel=1e-12)
    assert s["rmse_valid"] == pytest.approx(err.square().mean().sqrt().item(), rel=1e-12)
    assert math.isnan(s["sam"]) and not math.isnan(s["sam_valid"])  # upstream: a zero spectrum makes SAM undefined
    windows = ev.ssim_windows(valid)
    blocked = torch.zeros(P, P, dtype=torch.bool)
    blocked[10 - 5:14 + 5, 20 - 5:24 + 5] = True  # any window reaching the hole
    assert torch.equal(windows, ~blocked)
    expected = ev.ssim_map(target[None], pred[None])[:, :, ~blocked].mean().item()
    assert s["ssim_valid"] == pytest.approx(expected, rel=1e-12)

    nothing = ev.score(pred, target, *masks(torch.zeros(P, P, dtype=torch.bool)))
    assert all(math.isnan(nothing[m]) for m in ev.VALID_METRICS + ev.PIXEL_METRICS)


def test_ndvi_uses_b8_and_b4():
    target = torch.full((13, P, P), 0.2, dtype=torch.float64)
    target[config.NIR], target[config.RED] = 0.5, 0.1
    pred = target.clone()
    pred[8] = 0.9  # B8A is not the NDVI NIR band
    pred[2] = 0.9  # nor is B3 the red band
    assert ev.score(pred, target, *masks())["ndvi_mae"] == pytest.approx(0, abs=1e-15)
    pred[config.NIR] = 0.3  # NDVI 0.5 vs 0.4/0.6
    assert ev.score(pred, target, *masks())["ndvi_mae"] == pytest.approx(0.6667 - 0.5, abs=1e-4)
    pred[config.NIR, :, :P // 2] = 0
    pred[config.RED, :, :P // 2] = 0  # zero denominator in the prediction: those pixels are left out
    assert ev.score(pred, target, *masks())["ndvi_mae"] == pytest.approx(0.6667 - 0.5, abs=1e-4)
    assert (config.NIR, config.RED) == (7, 3) and config.S2_BANDS[7] == "B8" and config.S2_BANDS[3] == "B4"


def test_pixel_groups_and_empty_groups():
    target, pred = image(3), image(3).clone()
    cloud = torch.zeros(P, P, dtype=torch.bool)
    cloud[:, :8] = True
    pred[:, cloud] += 0.2  # error only under cloud
    s = ev.score(pred, target, *masks(cloud=cloud))
    assert s["mae_cloudy_px"] == pytest.approx(0.2, abs=1e-12) and s["mae_clear_px"] == 0
    none = ev.score(pred, target, *masks(cloud=torch.zeros(P, P, dtype=torch.bool)))
    assert math.isnan(none["mae_cloudy_px"])
    every = ev.score(pred, target, *masks(cloud=torch.ones(P, P, dtype=torch.bool)))
    assert math.isnan(every["mae_clear_px"])


def test_coverage_bins():
    assert [ev.coverage_bin(c) for c in (0, 0.199999, 0.2, 0.4, 0.6, 0.8, 0.999999, 1)] == [
        "[0.0,0.2)", "[0.0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]", "[0.8,1.0]", "[0.8,1.0]"]
    with pytest.raises(ValueError):
        ev.coverage_bin(1.000001)


def load_upstream():
    from fetch_upstream_metrics import FILES
    base = Path(os.environ.get("UNCRTAINTS_DIR", REPO / ".cache" / "uncrtaints"))
    if not (base / "model/src/learning/metrics.py").exists():
        pytest.skip("upstream metric code missing: uv run python scripts/fetch_upstream_metrics.py")
    for name, digest in FILES.items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == digest, f"{name} is not the pinned revision"
    path, modules = list(sys.path), set(sys.modules)
    sys.path.insert(0, str(base))
    try:
        spec = importlib.util.spec_from_file_location("uncrtaints_metrics", base / "model/src/learning/metrics.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = path
        for name in set(sys.modules) - modules:
            sys.modules.pop(name)
    return module


def smooth_pair(seed=0):
    g = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(torch.linspace(0, 1, 64, dtype=torch.float64),
                          torch.linspace(0, 1, 64, dtype=torch.float64), indexing="ij")
    b = torch.arange(13, dtype=torch.float64)[:, None, None]
    target = 0.3 + 0.2 * torch.sin(6 * x + 0.3 * b) * torch.cos(4 * y - 0.2 * b)
    target = target + 0.05 * torch.rand(13, 64, 64, generator=g, dtype=torch.float64)
    pred = target + 0.08 * torch.cos(5 * x * y + b) + 0.03 * torch.randn(13, 64, 64, generator=g, dtype=torch.float64)
    return pred.clamp(0, 1), target


# Upstream computes in the input dtype with a 2-D float32 window; ours is float64 with the same float32 1-D
# weights applied separably, which leaves about 1.5e-7 in SSIM
UPSTREAM_TOL = {
    torch.float64: dict(psnr=1e-9, ssim=5e-7, sam=1e-9, mae=1e-12, rmse=1e-12),
    torch.float32: dict(psnr=1e-5, ssim=1e-6, sam=1e-5, mae=1e-7, rmse=1e-7),
}


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_matches_upstream_img_metrics(dtype):
    upstream = load_upstream()
    for seed in range(3):
        pred, target = smooth_pair(seed)
        ref = upstream.img_metrics(target[None].to(dtype), pred[None].to(dtype))
        ours = ev.score(pred, target, *masks(size=64))
        for m, tol in UPSTREAM_TOL[dtype].items():
            assert ours[m] == pytest.approx(ref[m.upper()], abs=tol), (m, seed)
        assert 20 < ours["psnr"] < 30 and 0.5 < ours["ssim"] < 0.9 and 5 < ours["sam"] < 20  # nondegenerate


def test_upstream_edge_cases():
    upstream = load_upstream()
    pred, target = smooth_pair()
    ref = upstream.img_metrics(target[None], target[None])
    ours = ev.score(target, target, *masks(size=64))
    assert ref["PSNR"] == ours["psnr"] == math.inf
    target[:, 0, 0] = 0
    ref = upstream.img_metrics(target[None], pred[None])
    ours = ev.score(pred, target, *masks(size=64))
    assert math.isnan(ref["SAM"]) and math.isnan(ours["sam"])
    agg = upstream.avg_img_metrics()  # upstream mean skips NaN and keeps inf
    for v in (1.0, math.nan, 3.0):
        agg.add({"SAM": v})
    for v in (30.0, math.inf):
        agg.add({"PSNR": v})
    assert agg.value()["SAM"] == ev.mean([1.0, 3.0]) and agg.value()["PSNR"] == math.inf


def test_cloud_mask_matches_s2cloudless():
    try:
        from s2cloudless import S2PixelCloudDetector
    except (ImportError, OSError) as exc:  # lightgbm needs libomp
        pytest.skip(f"s2cloudless unavailable: {exc}")
    det = S2PixelCloudDetector(**config.S2CLOUDLESS)
    rng = np.random.default_rng(0)
    probs = np.round(rng.random((4, 64, 64)) ** 2 * 255).astype(np.uint8).astype(np.float32) / 255.0
    probs[1, :20] = 1.0
    expected = det.get_mask_from_prob(probs)
    assert np.array_equal(np.stack([ev.cloud_mask(p) for p in probs]), expected.astype(bool))


# ---------------------------------------------------------------- CLI and CSVs


def test_baseline_cli_without_model_or_cuda(tmp_path):
    root, index = make_index(tmp_path, five_test_images())
    poison = tmp_path / "poison"
    poison.mkdir()
    (poison / "model.py").write_text("raise ImportError('baseline must not import model.py')\n")
    env = dict(os.environ, PYTHONPATH=str(poison), CUDA_VISIBLE_DEVICES="")
    code = ("import runpy, sys; sys.argv = ['evaluate.py', *sys.argv[1:]]; "
            "runpy.run_path('evaluate.py', run_name='__main__'); "
            "bad = [m for m in ('model', 's2cloudless', 'lightgbm') if m in sys.modules]; "
            "assert not bad, bad; import torch; assert not torch.cuda.is_initialized()")
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-c", code, "--root", root, "--index", index, "--out", out,
                    "--split", "test", "--workers", "0"], cwd=REPO, env=env, check=True)
    assert sorted(p.name for p in out.iterdir()) == ["baseline_per_image.csv", "summary.csv"]


def test_baseline_csv_and_summary(tmp_path):
    images = five_test_images()
    root, index = make_index(tmp_path, images)
    run(root, index, tmp_path / "out", "--split", "test")
    rows = read_csv(tmp_path / "out/baseline_per_image.csv")
    assert list(rows[0])[:len(REQUIRED_BASELINE)] == REQUIRED_BASELINE
    assert list(rows[0]) == ev.BASELINE_FIELDS
    index_rows = {r["id"]: r for r in read_csv(index)}
    assert [r["id"] for r in rows] == list(index_rows) and len({r["id"] for r in rows}) == 5
    assert all(r["coverage"] == index_rows[r["id"]]["coverage"] for r in rows)  # copied, not recomputed
    assert [r["season"] for r in rows] == ["spring", "spring", "summer", "fall", "winter"]

    by_id = {r["id"]: r for r in rows}
    clear_only, cloud_only = by_id["ROIs1158_spring_106_p1"], by_id["ROIs1868_summer_119_p3"]
    assert clear_only["mae_cloudy_px"] == "nan" and clear_only["n_cloudy_px"] == "0"
    assert cloud_only["mae_clear_px"] == "nan" and cloud_only["n_clear_px"] == "0"
    half = by_id["ROIs1158_spring_106_p2"]
    assert int(half["n_cloudy_px"]) + int(half["n_clear_px"]) == P * P and 0.5 < float(half["cloudy_px_frac"]) < 1
    expected_mae = np.abs(images[1]["cloudy"].astype(np.float64) - images[1]["clear"]).mean() / 10000
    assert float(half["mae"]) == pytest.approx(expected_mae, rel=1e-9)

    summary = read_csv(tmp_path / "out/summary.csv")
    assert list(summary[0]) == ev.SUMMARY_FIELDS
    assert {r["method"] for r in summary} == {"baseline"}
    psnr = {(r["group_by"], r["group"]): r for r in summary if r["metric"] == "psnr"}
    assert psnr[("all", "all")]["n_images"] == "5"
    counts = {g: int(psnr[("coverage", g)]["n_images"]) for g in ev.COVERAGE_BINS}
    assert counts == {"[0.0,0.2)": 1, "[0.2,0.4)": 2, "[0.4,0.6)": 0, "[0.6,0.8)": 0, "[0.8,1.0]": 2}
    assert sum(counts.values()) == 5
    empty = psnr[("coverage", "[0.4,0.6)")]
    assert empty["mean"] == "nan" and empty["n"] == "0"
    assert {g: int(psnr[("season", g)]["n_images"]) for g in ev.SEASONS} == dict(spring=2, summer=1, fall=1, winter=1)
    cloudy_mae = next(r for r in summary if r["metric"] == "mae_cloudy_px" and r["group"] == "all")
    assert (cloudy_mae["n"], cloudy_mae["n_nan"]) == ("4", "1")
    assert float(cloudy_mae["mean"]) == pytest.approx(
        np.mean([float(r["mae_cloudy_px"]) for r in rows if r["mae_cloudy_px"] != "nan"]), rel=1e-9)
    meta = summary[0]
    assert meta["run_kind"] == "development"  # 4 of the 10 test scenes
    assert meta["benchmark_check"].startswith("MISMATCH: 5 images, paper has 7893; 4 of 10 test scenes")
    assert (meta["split"], meta["limit"]) == ("test", "")
    assert meta["upstream_metrics"] == ev.UPSTREAM and meta["metric_revision"] == ev.METRIC_REVISION


def test_final_run_needs_every_test_scene(tmp_path, monkeypatch):
    scenes = sorted(config.SPLITS["test"])
    images = [sample(s.split("_s1/")[0], s.rsplit("_", 1)[1], 1, seed=i) for i, s in enumerate(scenes)]
    root, index = make_index(tmp_path, images)
    run(root, index, tmp_path / "all")
    meta = read_csv(tmp_path / "all/summary.csv")[0]
    assert meta["run_kind"] == "final" and meta["n_scenes"] == "10"
    assert meta["benchmark_check"] == "MISMATCH: 10 images, paper has 7893"
    monkeypatch.setattr(ev, "TEST_PATCHES", 10)
    run(root, index, tmp_path / "ok")
    assert read_csv(tmp_path / "ok/summary.csv")[0]["benchmark_check"] == "ok: 10 images, 10 scenes"
    run(root, index, tmp_path / "limited", "--limit", 9)
    assert read_csv(tmp_path / "limited/summary.csv")[0]["run_kind"] == "development"


def test_batch_size_does_not_change_scores(tmp_path):
    images = [sample("ROIs1158_spring", 106, p, seed=p, error=200 * p) for p in (1, 2, 3)]
    root, index = make_index(tmp_path, images)
    results = []
    for bs in (1, 2):
        run(root, index, tmp_path / f"bs{bs}", "--batch-size", bs)
        results.append({r["id"]: r for r in read_csv(tmp_path / f"bs{bs}/baseline_per_image.csv")})
    one, two = results
    assert len({r["mae"] for r in one.values()}) == 3  # the images really have different errors
    assert one == two


def test_paired_means_use_common_ids():
    rows = lambda vals: [dict(id=str(i), season="spring", coverage="0.1", **{m: v for m in ev.SCORES})
                         for i, v in enumerate(vals)]
    out = ev.summarize({"baseline": rows([1.0, math.nan, 3.0]), "raw": rows([2.0, 4.0, math.inf])}, {})
    get = {(r["method"], r["group"]): r for r in out if r["metric"] == "sam"}
    assert get[("baseline", "all")]["mean"] == 2.0 and get[("baseline", "all")]["n_nan"] == 1
    assert get[("raw", "all")]["mean"] == math.inf and get[("raw", "all")]["n_inf"] == 1
    assert get[("raw", "all")]["paired_n"] == 2 and get[("raw", "all")]["paired_mean"] == math.inf
    assert get[("baseline", "all")]["paired_mean"] == 2.0
    assert get[("baseline", "summer")]["n_images"] == 0 and math.isnan(get[("baseline", "summer")]["mean"])
    with pytest.raises(ValueError, match="same unique ids"):
        ev.summarize({"baseline": rows([1.0]), "raw": rows([1.0, 2.0])}, {})


def test_empty_split_limit_and_overwrite(tmp_path, capsys):
    images = [sample("ROIs1158_spring", 1, p, split="train", seed=p) for p in range(3)]
    root, index = make_index(tmp_path, images)
    with pytest.raises(SystemExit) as exc:
        run(root, index, tmp_path / "out", "--split", "test")
    assert exc.value.code == 2
    printed = capsys.readouterr().out
    assert "No test images" in printed and "train: 3 images, 1 scenes" in printed and "test: 0 images" in printed
    ev.main(["--index", str(index), "--list-splits"])
    assert "val: 0 images, 0 scenes" in capsys.readouterr().out

    run(root, index, tmp_path / "out", "--split", "train", "--limit", 2)
    rows = read_csv(tmp_path / "out/baseline_per_image.csv")
    meta = read_csv(tmp_path / "out/summary.csv")[0]
    assert len(rows) == 2 and (meta["run_kind"], meta["limit"], meta["n_split"]) == ("development", "2", "3")
    with pytest.raises(SystemExit, match="already has"):
        run(root, index, tmp_path / "out", "--split", "train")
    run(root, index, tmp_path / "out", "--split", "train", "--overwrite")
    assert len(read_csv(tmp_path / "out/baseline_per_image.csv")) == 3


def test_coverage_mask_reproduced_from_build_index(tmp_path):
    try:
        from build_index import build
    except (ImportError, OSError) as exc:
        pytest.skip(f"s2cloudless unavailable: {exc}")
    from test_pipeline import make_fake
    make_fake(tmp_path / "raw")
    build(tmp_path / "raw", tmp_path / "derived", workers=1, allow_partial=True)
    run(tmp_path / "raw", tmp_path / "derived/index.csv", tmp_path / "out", "--split", "train")
    for r in read_csv(tmp_path / "out/baseline_per_image.csv"):
        # Same post-processing as coverage; the saved probability is rounded to 8 bits
        assert float(r["cloudy_px_frac"]) == pytest.approx(float(r["coverage"]), abs=0.01), r["id"]
