# Results and discussion (draft, section D)

Numbers: `results/run1/tables.md` and `results/run1/results.json`, regenerated with `scripts/results.py`.
Figures: `results/run1/training.png`, `results/run1/psnr_by_coverage.png`, `results/run1/test/examples.png`.

## Setup in one paragraph

We trained the radar-guided U-Net for 18 hours on one NVIDIA A40 (batch 16, 61 epochs) and kept the EMA weights with the best validation PSNR, from epoch 17. We scored it on the 10 official test scenes with eight-view test-time augmentation and the UnCRtainTS metric code. Our index has 7,899 test patches where the dataset paper lists 7,893, so the counts differ by 6 patches (0.08%). We report two outputs. The **raw reconstruction** is the model's full prediction. The **cloud-weighted reconstruction** keeps the input pixels wherever the model's cloud map says "clear". As a no-model baseline we score the cloudy input itself.

## Main result

| Method | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | SAM (°) ↓ |
|---|---|---|---|---|
| Ours: raw reconstruction | **29.25** | **0.889** | **0.0269** | **8.27** |
| Ours: cloud-weighted reconstruction | 27.33 | 0.856 | 0.0326 | 9.27 |
| Cloudy input (no model) | 18.14 | 0.659 | 0.1167 | 13.37 |
| Simulation-Fusion GAN* | 24.73 | 0.701 | 0.045 | 16.63 |
| DSen2-CR* | 27.76 | 0.874 | 0.031 | 9.47 |
| UnCRtainTS L2* | 28.90 | 0.880 | 0.027 | 8.32 |
| ACA-Net* | 29.78 | 0.896 | 0.025 | 7.77 |

\* Published values from the [SEN12MS-CR benchmark](https://patricktum.github.io/cloud_removal/sen12mscr/), shown for reference only. Those methods use the same test scenes but other loaders and an earlier dataset version, so these are not like-for-like comparisons. The full table is in `tables.md`.

The raw reconstruction adds **11.1 dB** over the cloudy input and cuts MAE by a factor of 4.3. It beats the cloudy input on 7,858 of 7,899 patches (99.5%). The proposal set two goals: beat Simulation-Fusion GAN (24.73 dB) and reach DSen2-CR (27.76 dB). On the reference numbers we clear both, by 4.5 dB and 1.5 dB. We also land between UnCRtainTS and ACA-Net on all four metrics. The recent diffusion and transformer models (31.8–33.4 dB) remain well ahead.

## Effect of cloud cover (`psnr_by_coverage.png`)

| Coverage | n | Cloudy input | Raw | Cloud-weighted | Raw gain |
|---|---|---|---|---|---|
| 0–20% | 1,263 | 26.77 | 31.66 | 28.49 | +4.89 |
| 20–40% | 870 | 21.01 | 30.91 | 27.14 | +9.90 |
| 40–60% | 1,140 | 18.46 | 30.21 | 27.15 | +11.74 |
| 60–80% | 1,419 | 17.14 | 28.83 | 27.06 | +11.69 |
| 80–100% | 3,207 | 14.30 | 27.69 | 27.11 | +13.39 |

The cloudy input falls by 12.5 dB from the clearest bin to the cloudiest. Our raw output falls by only 4.0 dB, so the gain over the input grows with cloud cover. Even at 80–100% cover, where the optical input shows almost nothing, the model reaches 27.7 dB. There it relies on the radar and on what it has learned about typical land cover. 41% of test patches fall in this hardest bin, so it dominates the overall mean.

## Effect of season

| Season | n | Cloudy input | Raw | Raw gain |
|---|---|---|---|---|
| Spring | 3,983 | 18.72 | 28.67 | +9.94 |
| Summer | 1,565 | 16.67 | 30.16 | +13.49 |
| Fall | 784 | 17.88 | 27.57 | +9.69 |
| Winter | 1,567 | 18.28 | 30.65 | +12.37 |

Spring has half the test patches and sits below the overall mean, mostly because of scene 44 (see failure cases). Fall is lowest, but it is a single scene (784 patches), so the per-season numbers mainly reflect one or two scenes each. Read them as differences between scenes, not between seasons. Scene means range from 26.2 dB (summer scene 119) to 34.1 dB (summer scene 73).

## Why the cloud-weighted output is worse

We expected that keeping clear pixels untouched would help. In practice it costs 1.9 dB overall, and it beats raw on only 868 patches (11%). The diagnostics show why:

| Output | MAE on cloudy px | MAE on clear px | NDVI MAE |
|---|---|---|---|
| Cloudy input | 0.1448 | 0.0403 | 0.1924 |
| Raw | 0.0282 | 0.0246 | 0.1193 |
| Cloud-weighted | 0.0328 | 0.0337 | 0.1207 |

Even pixels that s2cloudless calls clear differ from the target (MAE 0.040). The cloudy and clear images were taken on different dates, so thin haze, lighting and changes on the ground all separate them. The model corrects these differences too, and passing the input through brings them back. The cloud map also limits the blend. It is learned from s2cloudless, which works on a coarse grid, so the blend shows blocky edges (visible in the 80–100% example of `examples.png`). The gap shrinks as cover rises (3.2 dB at 0–20%, 0.6 dB at 80–100%), because more of the image comes from the model either way. The cloud-weighted output is still useful when untouched clear pixels matter more than average error, but raw is our headline number.

## Training and checkpoint choice (`training.png`)

Training L1 falls throughout the 18 hours. The cloud BCE levels off at about 0.31 within the first hour. Its targets are soft s2cloudless probabilities, so its minimum is above zero. Validation PSNR peaks at 29.50 dB at epoch 17 (about 5 hours in), then drifts down to 29.22 dB by epoch 61. The model starts to overfit the training scenes even as the training loss keeps falling.

| Epoch | Val PSNR | Test PSNR | SSIM | MAE | SAM |
|---|---|---|---|---|---|
| **17 (selected)** | 29.50 | 29.25 | 0.889 | 0.0269 | 8.27 |
| 42 | 29.37 | 29.20 | 0.892 | 0.0270 | 8.13 |
| 61 | 29.22 | 29.18 | 0.893 | 0.0269 | 8.07 |

The later checkpoints lose 0.05–0.07 dB of PSNR but gain SSIM and SAM. Choosing by validation PSNR therefore favours average pixel error over structure and spectral shape. Any of the three is a defensible final model. We report epoch 17 because it was chosen before looking at the test set.

## Failure cases (`examples.png`, last three rows)

Only 41 patches get worse than the cloudy input, and 25 of them come from one scene, spring scene 44. It also holds the three lowest-PSNR patches (17.3–17.4 dB). In these patches the cloudy image shows green, partly flooded fields, while the clear target shows the same fields as bare brown soil. The ground changed between the two dates. The model reconstructs the scene as it looked under the clouds, which is arguably right, but the metric compares against the later date. Most other regressions have almost no cloud (34 of 41 are below 30% cover). For those the input is already close to the target, so a small correction error can make it worse. These are limits of the benchmark (one target date) more than errors in cloud removal.

## Limitations

- A single training run with one seed, so we have no error bars. The checkpoint comparison suggests differences under about 0.1 dB are noise.
- The test set has 7,899 patches, not the paper's 7,893, and the published methods used an earlier dataset version. The comparison with them is indicative only.
- We have no shadow mask. Cloud shadows count as "clear" in the cloud-weighted output and in the cloudy/clear pixel split.
- Validation picks the checkpoint by PSNR alone (see above).
