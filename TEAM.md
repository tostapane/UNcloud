# Team

| Person | Role | Files |
|---|---|---|
| **A: Leo** | Data pipeline, training | `build_index.py`, `train.py` |
| **B** | Model design and implementation | `model.py` |
| **C** | Evaluation | `evaluate.py` |
| **D** | Results, figures, report and slides | `results.py`, `figures.py` |

## A: training

Starting values, to be adjusted after a short test run:

| Setting | Value |
|---|---|
| Optimiser | AdamW, lr 2e-4, weight decay 0.01 |
| Schedule | warm-up, then cosine decay; length set from measured speed (40–80 passes over the data) |
| Batch / precision | Start at 8 patches with bf16 and gradient clipping. Try 16 and 32 on the training GPU. Choose by training patches/s and available memory. If throughput is similar, use the smaller batch. |
| Weights | exponential moving average (decay 0.999) |
| Checkpoints | every 30 min, with resume; best model picked on the validation split |

## B: model

We train a radar-guided residual U-Net from scratch on full 256 × 256 patches. The model has an estimated 11M parameters.

| Part | Specification |
|---|---|
| Input | 13 cloudy Sentinel-2 bands followed by 2 Sentinel-1 radar bands (VV, VH) |
| Stem | 3 × 3 conv, 15 → 32 channels |
| Encoder | At resolutions 256, 128, 64, 32 and 16 px, use widths 32, 64, 128, 256 and 256 with 1, 1, 2, 2 and 2 residual blocks respectively. Downsample by stride 2 between levels. |
| Decoder | Upsample and concatenate the matching encoder skip at each level. Use 2 residual blocks at 32 and 64 px, then 1 at 128 and 256 px. Match the encoder width at each resolution. |
| Residual block | (GroupNorm → SiLU → 3 × 3 conv) × 2 + skip |
| Attention | One self-attention block at the 16 × 16 bottleneck |
| Correction head | Add a 13-band correction to the cloudy optical input. Zero-initialise the final convolution so the initial reconstruction equals the input. |
| Cloud head | One cloud logit per pixel. Apply sigmoid to obtain the predicted cloud probability. |

Both heads train from the first step with `loss = L1 + 0.01 × BCE`.

- **L1** is the mean absolute difference between the raw reconstruction and the clear target, averaged over all 13 bands at valid target pixels (`valid`).
- **BCE** uses `BCEWithLogitsLoss` on the cloud logits with the soft s2cloudless probabilities (`cloud_prob`) as targets. Average over pixels where at least one cloudy optical band is nonzero.

## C: evaluation

For every test image, the metrics of the official benchmark code (UnCRtainTS `metrics.py`), so our numbers are comparable with the published ones. One row per image could hold:

| Column | Meaning |
|---|---|
| `psnr`, `ssim`, `sam`, `mae`, `rmse` | model output vs clear image, all 13 bands |
| same with `_f` | "faithful" output: model where cloudy, input where clear |
| `mae_cloudy_px`, `mae_clear_px` | error on cloudy vs clear pixels |
| `ndvi_mae` | error on the vegetation index (NDVI) |
| `coverage` | cloud fraction, from `index.csv` |

The same script with the cloudy image as the "prediction" gives a no-model baseline. If there's time, running the published UnCRtainTS weights through it would give a fair comparison on our exact split.

## D: results and report

From the per-image CSVs and the training log, a possible set:

| Output | Content |
|---|---|
| Main table | mean metrics: our model, baseline, published (DSen2-CR 27.76 PSNR, …) |
| Coverage table | the same, in 5 cloud-cover bins |
| Season table | the same, by season |
| Example grid | radar, cloudy, prediction, clear, cloud map |
| Failure grid | the worst images, with a short reason each |
| Plots | PSNR vs cloud cover; training curves |

Then the report and slides: putting everyone's sections together.

Report sections: A dataset and training, B model, C evaluation, D introduction, results and discussion.
