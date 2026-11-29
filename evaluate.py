"""Score cloud removal per image with the UnCRtainTS benchmark metrics."""

import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import config

UPSTREAM_REVISION = "5e1f1b58e993645e765b64e10b6e9c7ff828b36f"
UPSTREAM = f"PatrickTUM/UnCRtainTS@{UPSTREAM_REVISION}:model/src/learning/metrics.py"

SSIM_WINDOW, SSIM_SIGMA = 11, 1.5
SSIM_C1, SSIM_C2 = 0.01 ** 2, 0.03 ** 2

METRICS = ["psnr", "ssim", "sam", "mae", "rmse"]
VALID_METRICS = [f"{m}_valid" for m in METRICS]
PIXEL_METRICS = ["mae_cloudy_px", "mae_clear_px", "ndvi_mae"]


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
