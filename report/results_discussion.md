# Results and discussion (draft, section D)

Numbers: `results/run1/tables.md` and `results/run1/results.json`, regenerated with `scripts/results.py`.
Figures: `results/run1/training.png`, `results/run1/psnr_by_coverage.png`, `results/run1/test/examples.png`.

## Setup in one paragraph

We trained the radar-guided U-Net for 18 hours on one NVIDIA A40 (batch 16, 61 epochs) and kept the EMA weights with the best validation PSNR, from epoch 17. We scored it on the 10 official test scenes with eight-view test-time augmentation and the UnCRtainTS metric code. Our index has 7,899 test patches where the dataset paper lists 7,893, so the counts differ by 6 patches (0.08%). We report two outputs. The **raw reconstruction** is the model's full prediction. The **cloud-weighted reconstruction** weights the raw prediction by the predicted cloud probability at each pixel and the cloudy input by the remaining weight. As a no-model baseline we score the cloudy input itself.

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

\* Published scores are reference values. DSen2-CR's published split file lists the same 10 test scenes as ours. Its paper used an earlier version of the dataset, before reprocessing to UTM. [DSen2-CR dataset notes](https://github.com/ameraner/dsen2-cr#dataset) · [Benchmark](https://patricktum.github.io/cloud_removal/sen12mscr/) · [Full table](../results/run1/tables.md)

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

We expected the blend to improve reconstruction in clear areas. It scores 1.9 dB below raw overall and beats raw on only 868 patches (11%).

| Output | MAE on cloudy px | MAE on clear px | NDVI MAE |
|---|---|---|---|
| Cloudy input | 0.1448 | 0.0403 | 0.1924 |
| Raw | 0.0282 | 0.0246 | 0.1193 |
| Cloud-weighted | 0.0328 | 0.0337 | 0.1207 |

Even pixels that s2cloudless labels clear differ from the target (input MAE 0.0403). The raw prediction reduces that error to 0.0246. Blending the input back in raises it to 0.0337. The 80–100% example in `examples.png` shows blocky edges. Upsampling the 60 m Sentinel-2 bands used by s2cloudless may contribute to that pattern. The PSNR gap between raw and blended output shrinks from 3.2 dB at 0–20% cover to 0.6 dB at 80–100% cover.

## Training and checkpoint choice (`training.png`)

Training L1 falls throughout the 18 hours. The cloud BCE levels off at about 0.31 within the first hour. Its targets are soft s2cloudless probabilities, so its minimum is above zero. Validation PSNR peaks at 29.50 dB at epoch 17 (about 5 hours in), then drifts down to 29.22 dB by epoch 61. The model starts to overfit the training scenes even as the training loss keeps falling.

| Epoch | Val PSNR | Test PSNR | SSIM | MAE | SAM |
|---|---|---|---|---|---|
| **17 (selected)** | 29.50 | 29.25 | 0.889 | 0.0269 | 8.27 |
| 42 | 29.37 | 29.20 | 0.892 | 0.0270 | 8.13 |
| 61 | 29.22 | 29.18 | 0.893 | 0.0269 | 8.07 |

The later checkpoints lose 0.05–0.07 dB of PSNR but gain SSIM and SAM. Choosing by validation PSNR therefore favours average pixel error over structure and spectral shape. Any of the three is a defensible final model. We report epoch 17 because it was chosen before looking at the test set.

## Failure cases (`examples.png`, last three rows)

Raw PSNR falls below the cloudy input on 41 patches. Of those, 25 come from spring scene 44 and 34 have less than 30% cloud cover. Scene 44 also contains the three lowest raw scores (17.3–17.4 dB). The cloudy images show green fields where the clear targets show brown soil. A change in field conditions between acquisitions could explain some of the error. The clear target shows the fields only on its acquisition date.

## Limitations

- We trained once with one seed. Estimating run-to-run variation would require additional runs.
- Our test set contains 7,899 patches. The dataset paper lists 7,893.
- We have no shadow mask. Cloud shadows count as "clear" in the cloud-weighted output and in the cloudy/clear pixel split.
- Validation picks the checkpoint by PSNR alone (see above).
