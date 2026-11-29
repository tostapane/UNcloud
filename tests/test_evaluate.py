"""Tests of evaluate.py on synthetic images with known errors and cloud maps."""

import math

import numpy as np
import pytest
import torch

import config
import evaluate as ev

P = 32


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
