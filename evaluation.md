# Evaluation

What `evaluate.py` measures and writes. Tests: `tests/test_evaluate.py`.

## Local checks

```bash
uv sync
uv run python scripts/fetch_upstream_metrics.py   # pinned UnCRtainTS metric code into .cache/
uv run pytest -rs tests/test_evaluate.py
```

Without the fetch step, the three upstream comparison tests skip.

## Running on the cloud container

Placeholder paths. `--root` holds the raw `ROIs*` folders; `--index` is `index.csv` from `scripts/build_index.py` with its `masks/` next to it.

```bash
# Test split should show 7,893 images and 10 scenes
uv run python evaluate.py --index /data/sen12mscr/derived/index.csv --list-splits

# Baseline (cloudy input as prediction; CPU, no model.py or checkpoint)
uv run python evaluate.py --root /data/sen12mscr/raw --index /data/sen12mscr/derived/index.csv \
    --split test --out results/test-baseline --device cpu

# Trained model: team model.py in the repo root, best.pt from train.py
uv run python evaluate.py --root /data/sen12mscr/raw --index /data/sen12mscr/derived/index.csv \
    --split test --out results/test-run1 --checkpoint /runs/run1/best.pt --tta

# Confirm the intended images were evaluated; expect: final 7893 10 ok: 7893 images, 10 scenes
uv run python -c "import csv; r = next(csv.DictReader(open('results/test-run1/summary.csv'))); \
print(r['run_kind'], r['n_evaluated'], r['n_scenes'], r['benchmark_check'])"
```

`run_kind` is `final` for an unlimited test run with 7,893 unique images and exactly the 10 official test scenes. An unlimited test run with a different count or scene set is marked `needs_review`. The `benchmark_check` column describes the mismatch. Limited runs and runs on training or validation data are marked `development`.

Use `--overwrite` to replace the CSVs and example sheet from an earlier run. The evaluator stages the new files while scoring and publishes them after the summary is complete.

Not yet run on real data: the baseline and the trained-checkpoint evaluation.

## Outputs

- `baseline_per_image.csv`: one row per image, scoring the cloudy input.
- `model_per_image.csv` (with `--checkpoint`): same ids and order; headline columns score the raw output, `*_f` columns the faithful output, `pred_cloud_frac` is the mean predicted cloud probability.
- `summary.csv`: one row per method × group × metric, with the run metadata on every row.
- `examples.png` (with `--examples` or training via `--final-eval`): one example per populated coverage bin and the three lowest raw PSNR cases, with input, reconstruction, target and cloud maps.

Per-image columns: `id`, `split`, `season`, `coverage` (copied from `index.csv`), the metrics below, pixel counts `n_valid_px`, `n_cloudy_px`, `n_clear_px`, `cloudy_px_frac` and `scene`. Undefined values are `nan`, perfect PSNR is `inf`.

## Model output

`best.pt` is rebuilt as `UNet(**model_args)` from `model.py` with strict loading. `latest.pt` is refused.

```
correction, logits = model(concatenate(cloudy, radar))
raw         = clamp(cloudy + correction, 0, 1)
probability = sigmoid(logits)
faithful    = (1 - probability) * cloudy + probability * raw
```

`--tta` averages the eight flips and rotations: the mean of the per-view `raw` and of the per-view probabilities, then the faithful blend of those means. `--bf16` runs the model under bf16 autocast.

## Metrics

Headline metrics follow UnCRtainTS `img_metrics` (revision `5e1f1b5`): each image on its own, all 13 bands and all pixels, on the [0, 1] scale.

| Metric | Definition |
|---|---|
| `rmse`, `mae` | over bands and pixels |
| `psnr` | 20 log10(1 / rmse) |
| `sam` | spectral angle per pixel in degrees, averaged; NaN if any spectrum is all zero |
| `ssim` | 11 × 11 Gaussian (σ = 1.5), zero padding, C1 = 0.01², C2 = 0.03² |

UnCRtainTS has no license, so `evaluate.py` reimplements these rather than copying them. The tests compare against the pinned upstream code: identical in float64 except SSIM (within 1.5e-7).

- `*_valid`: the same metrics over valid target pixels only. `ssim_valid` uses windows that lie entirely on valid pixels.
- `mae_cloudy_px`, `mae_clear_px`: MAE on pixels with a valid target and an observed cloudy input, split by the cloud mask. The mask is rebuilt from the saved s2cloudless probability with the same post-processing as `coverage`. Empty groups give NaN.
- `ndvi_mae`: mean |NDVI error| with NIR = B8, Red = B4, over valid pixels with a positive denominator.

## Summary

Groups: `all`, each season, and coverage bins `[0.0,0.2)` … `[0.8,1.0]`. Means skip NaN and keep `inf`, as upstream; `n`, `n_nan` and `n_inf` show how many of each. `paired_mean` and `paired_n` use only images defined for every method; use them to compare methods.

## Comparison with published numbers

Published results (DSen2-CR 27.76 dB, Simulation-Fusion GAN 24.73 dB) use the same test scenes but an earlier dataset version (see `data.md`). Running the published UnCRtainTS weights is optional (`TEAM.md`) and not implemented.
