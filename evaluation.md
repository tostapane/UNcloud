# Evaluation

What `evaluate.py` measures and writes, and what results, figures and the report can rely on.
Tests: `tests/test_evaluate.py`.

## Local checks

```bash
uv sync
uv run python scripts/fetch_upstream_metrics.py   # pinned UnCRtainTS metric code into .cache/ (gitignored)
uv run pytest -rs tests/test_evaluate.py
```

Read the skip list printed by `-rs`. Three tests skip, leaving the comparison with the official metrics unverified, if the fetch step was not run. Two skip if s2cloudless cannot load LightGBM; on macOS, run `brew install libomp`.

## Running on the cloud container

Paths are given at run time; the ones below are placeholders. `--root` is the raw folder with the `ROIs*` folders. `--index` is `index.csv` from `scripts/build_index.py`, with its `masks/` folder next to it. Run from the repo root.

```bash
# 1. The test split should show 7,893 images and 10 scenes
uv run python evaluate.py --index /data/sen12mscr/derived/index.csv --list-splits

# 2. Baseline (cloudy input as the prediction; CPU, no model.py or checkpoint)
#    writes results/test-baseline/baseline_per_image.csv and summary.csv
uv run python evaluate.py --root /data/sen12mscr/raw --index /data/sen12mscr/derived/index.csv \
    --split test --out results/test-baseline --device cpu

# 3. Trained model: the team model.py next to evaluate.py and best.pt (the validation-selected EMA model)
#    writes results/test-run1/baseline_per_image.csv, model_per_image.csv and summary.csv
uv run python evaluate.py --root /data/sen12mscr/raw --index /data/sen12mscr/derived/index.csv \
    --split test --out results/test-run1 --checkpoint /runs/run1/best.pt --tta

# 4. Confirm the intended test images were evaluated
uv run python -c "import csv; r = next(csv.DictReader(open('results/test-run1/summary.csv'))); \
print(r['run_kind'], r['n_evaluated'], r['n_scenes'], r['benchmark_check'])"
```

Expect `final 7893 10 ok: 7893 images, 10 scenes`. `development` means a partial split, a `--limit` or missing test scenes. `MISMATCH:` lists how the count or scenes differ from the paper. Each per-image CSV has `n_evaluated` rows, with unique ids matching the test rows of `index.csv`.

Pending until run on the container: the real-data baseline and the trained-checkpoint evaluation. Locally, only synthetic GeoTIFFs and a stand-in model have been evaluated.

- `--limit N` scores the first N images of the split (index order). Such runs are labelled `development`.
- An empty split stops with exit code 2 and prints the image and scene counts of every split.
- Files are written as `*.partial` and renamed at the end; an existing output folder is refused unless `--overwrite`.
- Cost on one CPU process: about 18 ms to read and 74 ms to score one 256 × 256 image per method, about 12 minutes for the baseline on 7,893 test images. Peak memory was about 0.5 GB; images are not stored.

## Output files

| File | Rows |
|---|---|
| `baseline_per_image.csv` | one per evaluated image |
| `model_per_image.csv` | one per evaluated image, same ids and order (only with `--checkpoint`) |
| `summary.csv` | one per method × group × metric, with the run metadata on every row |

Per-image columns. The required ones come first, in this order:

| Column | Meaning |
|---|---|
| `id`, `split`, `season` | from the index; season is `spring`, `summer`, `fall` or `winter` |
| `coverage` | copied verbatim from `index.csv` |
| `psnr`, `ssim`, `sam`, `mae`, `rmse` | headline metrics. Baseline file: the cloudy input. Model file: the raw output |
| `*_f` (model file) | the same for the faithful output, including `mae_cloudy_px_f`, `mae_clear_px_f`, `ndvi_mae_f` |
| `mae_cloudy_px`, `mae_clear_px` | MAE on cloudy and on clear pixels |
| `ndvi_mae` | NDVI error |
| `*_valid` | headline metrics over valid target pixels only |
| `pred_cloud_frac` (model file) | mean predicted cloud probability (after TTA averaging) |
| `n_valid_px`, `n_cloudy_px`, `n_clear_px` | pixels in each group (same for every method) |
| `cloudy_px_frac` | fraction of pixels in the rebuilt s2cloudless mask; matches `coverage` up to 8-bit storage of the probability |
| `scene` | radar scene folder, e.g. `ROIs1158_spring_s1/s1_106` |

Undefined values are written as `nan` and perfect PSNR as `inf`; pandas reads both as floats.

## Model output

`best.pt` from `train.py` is rebuilt as `UNet(**model_args)` from `model.py`, as in `train.py`, with `load_state_dict(strict=True)`, in `eval()` mode under `torch.inference_mode()`. The loader has no augmentation. `latest.pt` is refused: it holds the training weights, not the selected EMA model.

```
input       = concatenate(cloudy optical, radar)        # 13 + 2 channels, as train.py
correction, logits = model(input)
raw         = clamp(cloudy + correction, 0, 1)
probability = sigmoid(logits)                           # the model's own cloud map
faithful    = (1 - probability) * cloudy + probability * raw
```

The saved s2cloudless map is not used in the blend; it only defines the cloudy/clear pixel groups below.

**Eight-view TTA (`--tta`).** The views are k = 0–3 quarter turns (`torch.rot90` on the two spatial axes), each without and then with a left-right flip. Each view's correction and logits are mapped back (undo the flip, then rotate by −k) before use. `raw` is the mean of the eight per-view `clamp(cloudy + correction, 0, 1)` images, `probability` is the mean of the eight per-view sigmoids (probabilities are averaged, not logits), and `faithful` blends those two means. Without `--tta` this reduces to the formulas above. The setting is recorded in the `tta` column of `summary.csv`. `--bf16` runs the model under bf16 autocast like `train.py` on CUDA. The default is fp32 (`precision` column).

## Headline metrics (official)

Definitions of UnCRtainTS `img_metrics` (`model/src/learning/metrics.py`) and its SSIM helper `util/pytorch_ssim`, revision `5e1f1b58e993645e765b64e10b6e9c7ff828b36f`. Each image is scored on its own, as a 1 × 13 × 256 × 256 tensor on the [0, 1] scale. All 13 bands and all pixels are used, including invalid ones.

| Metric | Definition |
|---|---|
| `rmse` | sqrt(mean squared error over bands and pixels) |
| `psnr` | 20 log10(1 / rmse) |
| `mae` | mean absolute error over bands and pixels |
| `sam` | per pixel arccos(clamp(⟨t, p⟩ / ‖t‖ / ‖p‖, −1, 1)) over the 13 bands, in degrees, averaged over pixels |
| `ssim` | 11 × 11 Gaussian window (σ = 1.5) per band with zero padding, C1 = 0.01², C2 = 0.03², averaged over bands and pixels |

Implementation notes:

- **License.** The UnCRtainTS repository has no license file at this revision, so its code is not copied here. `evaluate.py` reimplements the definitions. `scripts/fetch_upstream_metrics.py` downloads the upstream files (sha256-pinned) into `.cache/` (gitignored), and the tests compare against them. The SSIM helper is identical to Po-Hsun Su's `pytorch-ssim` (MIT).
- **Precision.** Metrics are computed in float64. SSIM uses upstream's float32-normalised Gaussian weights applied as two 1-D filters, which is about 4× faster than the 2-D window.
- **Agreement with upstream** on deterministic 13-band 64 × 64 images (PSNR about 24 dB, SSIM 0.71, SAM 11°). Against upstream run in float64, PSNR, SAM, MAE and RMSE are identical and SSIM differs by at most 1.5e-7. Against upstream in float32, as it runs in practice, the largest differences are 1.1e-6 dB PSNR, 2.6e-7 SSIM, 1.4e-6° SAM and 4e-9 MAE/RMSE. Test tolerances are in `UPSTREAM_TOL`.
- **Edge cases, as upstream.** A perfect prediction gives `rmse = 0` and `psnr = inf`. Any pixel whose target or prediction spectrum is all zeros makes `sam` NaN for that image; invalid target pixels are all zeros, so this happens to every image with an invalid target pixel.
- **Aggregation, as upstream `avg_img_metrics`.** The mean over images skips NaN and keeps `inf`, so one perfect image makes the mean PSNR `inf`. `summary.csv` reports `n` (images contributing), `n_nan` and `n_inf` for every mean, so both cases are visible. PSNR is not capped (`train.py` caps its validation PSNR at 120 dB; evaluation does not).

## Valid-target-only metrics (`*_valid`)

A target pixel is valid when not all 13 raw clear bands are 0 (`valid` from `dataset.py`).

- `mae_valid`, `rmse_valid`: over valid pixels × 13 bands. `psnr_valid = 20 log10(1 / rmse_valid)`.
- `sam_valid`: mean angle over valid pixels. A valid pixel where the prediction is all zeros is still undefined and makes it NaN (upstream rule).
- `ssim_valid`: the same SSIM map as the headline (same Gaussian windows and zero padding), averaged over bands and over the positions whose whole 11 × 11 window lies on valid target pixels. Positions within 5 px of an invalid pixel are dropped. Out-of-image padding does not disqualify a window, so a fully valid image gives `ssim_valid == ssim` exactly.
- No valid pixels (or no qualifying window) gives NaN.

## Cloudy and clear pixels

`build_index.py` saves the soft s2cloudless probability (`masks/…`, uint8 = round(255 p)). Coverage comes from a different, post-processed binary mask that is not saved: the probability is averaged over a radius-4 disk, thresholded at > 0.4 and dilated with a radius-2 disk (`config.S2CLOUDLESS`, `S2PixelCloudDetector.get_mask_from_prob`).

`evaluate.py` rebuilds that binary mask from the saved probability with the same OpenCV operations (`cloud_mask`). It does not threshold the soft map directly. It does not import s2cloudless or LightGBM. The mask equals s2cloudless's own output on the same probabilities (tested). The only difference from the coverage mask is the 8-bit rounding of the saved probability: on 36 synthetic patches indexed by `build_index.py` (coverage 0 to 0.96), `cloudy_px_frac` and `coverage` differed by at most 1.2e-4. This has not been measured on real imagery.

A pixel counts toward a group only if the target is valid and the cloudy input is observed (not all 13 bands 0, the same rule as the cloud loss in `train.py`):

- cloudy pixel: valid, observed, binary mask 1;
- clear pixel: valid, observed, binary mask 0.

`mae_cloudy_px` and `mae_clear_px` average |prediction − target| over the 13 bands of those pixels. An empty group gives NaN, and `n_cloudy_px` / `n_clear_px` is 0. The same pixels are used for every method, so faithful vs raw on clear pixels shows exactly what the blend changes. The masks dilate cloud edges into the cloudy group, and cloud shadows are not detected, so they count as clear.

## NDVI

NDVI = (NIR − Red) / (NIR + Red), with NIR = B8 (band index 7) and Red = B4 (index 3) (`config.NIR`, `config.RED`), on the [0, 1] reflectance scale. It is computed separately for prediction and target, then `ndvi_mae` = mean |NDVI_pred − NDVI_target|. A pixel is included if the target is valid and the denominator is > 0 in both images. All outputs are nonnegative (raw is clamped and faithful is a convex blend), so NDVI stays in [−1, 1] without an epsilon. Optical values are clipped at 10000 before scaling, so very bright clouds saturate.

## Summary

Groups: `all`; `season` (spring, summer, fall, winter); `coverage` in five bins `[0.0,0.2)`, `[0.2,0.4)`, `[0.4,0.6)`, `[0.6,0.8)`, `[0.8,1.0]`. The bins are half-open except the last, so coverage 0 and 1 each fall in exactly one bin. Every group appears even when empty (`n_images = 0`, mean `nan`).

| Column | Meaning |
|---|---|
| `method` | `baseline`, `raw`, `faithful` |
| `mean`, `n`, `n_nan`, `n_inf` | mean over the group's images (NaN skipped, inf kept) and counts |
| `n_images` | images in the group |
| `paired_mean`, `paired_n` | mean over the images where the metric is defined for every method of the run; use these for method differences |
| metadata | `run_kind`, `benchmark_check`, `split`, `n_split`, `limit`, `n_evaluated`, `n_scenes`, `index` + `index_sha256`, `checkpoint` + `checkpoint_sha256`, `checkpoint_step`, `checkpoint_val_psnr`, `model_args`, `tta`, `precision`, `metric_revision` (`uncloud-eval-1`), `upstream_metrics`, `created_utc` |

Subgroup metrics (`mae_cloudy_px`, …) are averaged per image first, then over images, not pooled over pixels.

`run_kind` is `final` only for the whole test split (no `--limit`) of an index that contains all 10 official test scenes. Every other run is `development`. `benchmark_check` compares the test split with the paper's 7,893 patches and the 10 scenes, and starts with `MISMATCH:` if either differs. A full run whose patch count differs is still `final`, but report the check next to the numbers.

## Comparison with published numbers

Published results (DSen2-CR 27.76 dB PSNR, Simulation-Fusion GAN 24.73 dB) are on the same 10 test scenes but an earlier dataset version, so patch counts differ slightly (see `data.md`). Running the published UnCRtainTS weights through this script is optional (`TEAM.md`) and not implemented. It would need a wrapper that returns `(correction, logits)`.
