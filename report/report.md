# UNcloud: Radar-Guided Cloud Removal on SEN12MS-CR

[Team names] · [Course] · [Date]

## Abstract

Clouds hide much of what optical satellites record. We train a radar-guided residual U-Net with 11.4 million parameters to predict the clear Sentinel-2 image from a cloudy Sentinel-2 image and a Sentinel-1 radar image, using the SEN12MS-CR benchmark. The model predicts a correction to the cloudy input and, as a second output, a per-pixel cloud map learned from s2cloudless masks. After 18 hours of training on one GPU it reaches 29.25 dB PSNR, 0.889 SSIM, 0.027 MAE and 8.27° SAM on the 10 official test scenes, up from 18.14 dB for the cloudy input. On the published reference numbers this passes both goals of our proposal, Simulation-Fusion GAN (24.73 dB) and DSen2-CR (27.76 dB). The gain grows with cloud cover, reaching 13.4 dB on images that are 80–100% cloudy. Keeping the input pixels the model judges clear lowers every score, because even those pixels differ from the target, which was taken on a different date. The worst test cases come from land-cover change between the two dates, not from clouds.

## 1. Introduction

### The problem

Optical satellites such as Sentinel-2 image the whole land surface every few days in 13 spectral bands. These images are used to monitor crops, forests, water and urban growth. Clouds get in the way: at any moment roughly two thirds of the Earth is cloud-covered [King et al., 2013 — verify before submission]. Many acquisitions are partly or fully unusable, and in persistently cloudy regions and seasons, clear views can be weeks apart. Cloud removal tries to recover what the ground looked like under the clouds, so that more of the archive becomes usable.

From a single optical image the task is underdetermined. Under thin cloud or haze the surface is still partly visible and can be corrected. Under thick cloud the optical signal carries no information about the ground at all. Radar helps here. Sentinel-1 is a synthetic aperture radar that sees through clouds and records surface structure such as field boundaries, rivers, roads and buildings. It does not record colour or spectral reflectance. Combining the two gives a model the geometry from radar and whatever spectral information leaks through the clouds.

### Related work

Early approaches used conditional GANs to translate radar, or radar plus cloudy optical, into a clear image: McGAN [Enomoto et al., 2017], SAR-Opt-cGAN [Grohnfeldt et al., 2018], SAR2OPT [Bermudez et al., 2018], SpA GAN [Pan, 2020] and Simulation-Fusion GAN [Gao et al., 2020]. They reach about 24.7–25.9 dB PSNR on SEN12MS-CR. DSen2-CR [Meraner et al., 2020] replaced the GAN with a deep residual CNN that fuses radar and optical input and predicts a correction to the cloudy image. It reached 27.76 dB and became the common reference. Later work added global context and better fusion: GLF-CR [Xu et al., 2022] and ACA-Net [Huang et al., 2024]. UnCRtainTS [Ebel et al., 2023] also predicts per-pixel uncertainty. The current best results come from diffusion models (DiffCR [Zou et al., 2024], EMRDM [Liu et al., 2025]) and transformers (ECRformer [Zhang et al., 2026]), at 31.8–33.4 dB, with much larger models and training budgets.

### Our approach and goals

We train a radar-guided residual U-Net [Ronneberger et al., 2015] from scratch, with 11.4 million parameters (DSen2-CR has about 19 million). It predicts a correction to the cloudy image instead of a whole new image, uses self-attention at its coarsest resolution to fill large cloud gaps, and predicts a cloud map as a second output. Our proposal set two goals: beat Simulation-Fusion GAN (24.73 dB) and reach DSen2-CR (27.76 dB).

### Contributions

- A compact model that reaches 29.25 dB PSNR on the official test scenes after 18 hours on a single GPU, which clears both proposal goals on the published reference numbers.
- A leak-free data split. The official loader matches scene names by substring, which puts 6 test and 3 validation scenes into training. We match exact names, which gives the same 10 test scenes DSen2-CR used.
- An evaluation that reimplements the benchmark's official metrics, checked against the original code, with results overall, by cloud cover and by season, alongside a no-model baseline.
- An analysis of where the model helps and fails, including why keeping "clear" input pixels lowers the scores and why the worst cases come from land-cover change between acquisition dates.

Section 2 describes the data, Section 3 the model, Section 4 training and Section 5 the evaluation protocol. Sections 6 and 7 present and discuss the results, and Section 8 concludes.

## 2. Dataset and preprocessing

### SEN12MS-CR

SEN12MS-CR [Ebel et al., 2021] holds 122,218 co-registered triplets of 256 × 256 patches (about 2.5 × 2.5 km at 10 m) from 175 scenes worldwide, covering all four seasons. Each triplet has:

- a cloudy Sentinel-2 image, 13 bands (B1 to B12, including B8A), top-of-atmosphere reflectance × 10,000, stored as 16-bit integers;
- a clear Sentinel-2 image of the same place on a different date, the target;
- a Sentinel-1 radar image with two polarisations, VV and VH, in decibels.

Neighbouring patches overlap by half a patch. The clear images are cloud-free mosaics checked by the dataset authors, so we treat them as cloud-free.

### Scaling and invalid pixels

Optical values are clipped to [0, 10,000] and divided by 10,000. Radar is clipped to [−25, 0] dB for VV and [−32.5, 0] dB for VH, the ranges used by DSen2-CR and GLF-CR, and each channel is rescaled to [0, 1]. Invalid values are set to 0 after scaling. An optical pixel counts as invalid when all 13 bands are exactly 0, and a radar pixel when it was not a finite number. Training drops samples whose clear target is more than half invalid; validation and test keep every sample, so the test set stays the official one.

### Cloud masks

SEN12MS-CR does not say which pixels are cloudy. We ran the s2cloudless detector [Zupanc, 2017 — verify] once on every cloudy image, with the settings of the official loader (threshold 0.4, averaging over 4 pixels, dilation 2, all bands), and stored the cloud probability per pixel. The masks serve three purposes: they are the training target of the model's cloud head, they give each patch a cloud-coverage fraction, and they split pixels into cloudy and clear for evaluation. They are never an input to the model.

### Split

We use the official lists of 10 validation and 10 test scenes and train on the remaining 155. Scene names are matched exactly. The official loader matches by substring, so its training entry `s1_1` also matches `s1_106`, `s1_123` and `s1_140`, which places 6 test scenes and 3 validation scenes in training; we do not reproduce that leak. DSen2-CR's published split uses the same 10 test scenes. Triplets missing one of the three images are left out. This gives about 107,000 training patches and 7,899 test patches; the dataset paper lists 7,893 test patches, so our count differs by 6 (0.08%).

During training, each sample is flipped and rotated by a random multiple of 90°, identically for all images and masks.

## 3. Model

The model is a residual U-Net that takes 15 channels, the 13 cloudy optical bands followed by the 2 radar bands, and returns a 13-band correction and a 1-channel cloud logit per pixel.

- **Encoder:** a 3 × 3 convolution lifts the input to 32 channels. Five levels at 256, 128, 64, 32 and 16 pixels have widths 32, 64, 128, 256 and 256 and hold 1, 1, 2, 2 and 2 residual blocks. Stride-2 convolutions move between levels.
- **Residual block:** GroupNorm [Wu & He, 2018], SiLU and a 3 × 3 convolution, twice, plus a skip connection. There is no batch normalisation, so small batches behave the same as large ones.
- **Bottleneck:** one multi-head self-attention block [Vaswani et al., 2017] with 8 heads at 16 × 16, so every location can use context from the whole patch when filling large holes.
- **Decoder:** at each level the features are upsampled, concatenated with the encoder's skip connection and fused by a convolution, followed by 2 residual blocks at 32 and 64 pixels and 1 at 128 and 256 pixels.
- **Heads:** two 3 × 3 convolutions on the final features. The correction head's weights and bias start at zero, so before training the reconstruction equals the cloudy input and the model only has to learn what to change. The cloud head predicts one logit per pixel.

The model has 11,381,198 parameters. At test time it gives three outputs:

```
raw          = clamp(cloudy + correction, 0, 1)
cloud map    = sigmoid(logits)
cloud-weighted = (1 − cloud map) × cloudy + cloud map × raw
```

The cloud-weighted output keeps the input wherever the model sees no cloud, so in principle it cannot damage parts of the image that were already fine.

## 4. Training

The loss is

    loss = L1 + 0.01 × BCE

- **L1** is the mean absolute difference between the raw reconstruction and the clear target over all 13 bands, on pixels where the target is valid. It is the same quantity as the benchmark's MAE, so we optimise what we report.
- **BCE** is binary cross-entropy between the cloud logits and the soft s2cloudless probabilities, on pixels where the cloudy input has at least one non-zero band. Its small weight keeps it a helper task.

We used AdamW [Loshchilov & Hutter, 2019] with weight decay 0.01 and a peak learning rate of 2 × 10⁻⁴, warmed up over the first 1% of the time budget and then decayed to zero on a cosine schedule. The schedule follows elapsed training time, not steps, so a fixed budget always completes it. Gradients were clipped to norm 1, the forward pass ran under bfloat16 autocast, and an exponential moving average of the weights (decay 0.999) was kept for validation and testing.

The run used one NVIDIA A40 for 18 hours of training time with batch size 16 and 8 data-loading workers, at a median of 99 patches per second. That is about 406,000 steps: 60 full passes over the training set plus 63% of a 61st. After each pass we computed the mean PSNR of the averaged weights on the validation scenes and kept the best checkpoint, from epoch 17 at 29.50 dB. Checkpoints were saved every 30 minutes so the run could resume.

## 5. Evaluation protocol

We score the 7,899 patches of the 10 official test scenes with the metrics of the benchmark's reference code (UnCRtainTS `img_metrics`, revision `5e1f1b5`). Each image is scored on its own over all 13 bands and all pixels on the [0, 1] scale, then the scores are averaged:

| Metric | Definition |
|---|---|
| PSNR | 20 log₁₀(1 / RMSE), in dB, higher is better |
| SSIM [Wang et al., 2004] | 11 × 11 Gaussian window (σ = 1.5), higher is better |
| SAM [Kruse et al., 1993] | mean angle between predicted and true spectra per pixel, in degrees, lower is better |
| MAE | mean absolute error, lower is better |

The reference code has no licence, so we reimplemented the metrics and tested them against it: they agree exactly in 64-bit floating point, except SSIM, which agrees to within 1.5 × 10⁻⁷.

Each test image is predicted in eight orientations (flips and 90° rotations) and the predictions are averaged. We also report:

- **a no-model baseline:** the cloudy input scored as if it were the prediction;
- **groups:** results by season and by cloud coverage in five 20% bins. All methods are compared on the same patches in each group;
- **cloudy-pixel and clear-pixel MAE:** MAE on pixels the s2cloudless mask marks cloudy and clear;
- **NDVI error:** mean absolute error of the vegetation index computed from bands B8 and B4, as a downstream measure.

Published results come from the SEN12MS-CR benchmark page. Those methods use the same test scenes, but other loaders and an earlier version of the dataset, so we report them as reference values, not a like-for-like comparison.

## 6. Results

### Main result

Table 1. Test results. Ours: 7,899 patches, 10 scenes, eight-view averaging.

| Method | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | SAM (°) ↓ |
|---|---|---|---|---|
| Ours: raw reconstruction | **29.25** | **0.889** | **0.0269** | **8.27** |
| Ours: cloud-weighted reconstruction | 27.33 | 0.856 | 0.0326 | 9.27 |
| Cloudy input (no model) | 18.14 | 0.659 | 0.1167 | 13.37 |
| McGAN* | 25.14 | 0.744 | 0.048 | 15.68 |
| SAR-Opt-cGAN* | 25.59 | 0.764 | 0.043 | 15.49 |
| SAR2OPT* | 25.87 | 0.793 | 0.042 | 14.79 |
| SpA GAN* | 24.78 | 0.754 | 0.045 | 18.09 |
| Simulation-Fusion GAN* | 24.73 | 0.701 | 0.045 | 16.63 |
| DSen2-CR* | 27.76 | 0.874 | 0.031 | 9.47 |
| GLF-CR* | 28.64 | 0.885 | 0.028 | 8.98 |
| UnCRtainTS L2* | 28.90 | 0.880 | 0.027 | 8.32 |
| ACA-Net* | 29.78 | 0.896 | 0.025 | 7.77 |
| DiffCR* | 31.77 | 0.902 | 0.019 | 5.82 |
| EMRDM* | 32.14 | 0.924 | 0.018 | 5.27 |
| ECRformer-Light* | 32.75 | 0.920 | 0.018 | 5.03 |
| ECRformer* | 33.37 | 0.932 | 0.016 | 4.69 |

\* Published values from the [SEN12MS-CR benchmark](https://patricktum.github.io/cloud_removal/sen12mscr/), for reference only.

The raw reconstruction adds 11.1 dB over the cloudy input and cuts MAE by a factor of 4.3. It beats the cloudy input on 7,858 of the 7,899 patches (99.5%). On the reference numbers it clears both proposal goals, Simulation-Fusion GAN by 4.5 dB and DSen2-CR by 1.5 dB, and sits between UnCRtainTS and ACA-Net on all four metrics. The recent diffusion and transformer models remain well ahead.

### Cloud cover

Table 2. PSNR (dB) by cloud coverage.

| Coverage | Patches | Cloudy input | Raw | Cloud-weighted | Raw gain |
|---|---|---|---|---|---|
| 0–20% | 1,263 | 26.77 | 31.66 | 28.49 | +4.89 |
| 20–40% | 870 | 21.01 | 30.91 | 27.14 | +9.90 |
| 40–60% | 1,140 | 18.46 | 30.21 | 27.15 | +11.74 |
| 60–80% | 1,419 | 17.14 | 28.83 | 27.06 | +11.69 |
| 80–100% | 3,207 | 14.30 | 27.69 | 27.11 | +13.39 |

![PSNR by cloud coverage](../results/run1/psnr_by_coverage.png)

Figure 1. Mean test PSNR by cloud coverage for the three outputs.

The cloudy input falls by 12.5 dB from the clearest bin to the cloudiest. Our raw output falls by only 4.0 dB, so the gain over the input grows with cloud cover. Even at 80–100% cover, where the optical input shows almost nothing, the model reaches 27.7 dB, relying on the radar and on what it has learned about typical land cover. That bin holds 41% of the test patches, so it dominates the overall mean.

### Season

Table 3. PSNR (dB) by season.

| Season | Patches | Cloudy input | Raw | Cloud-weighted | Raw gain |
|---|---|---|---|---|---|
| Spring | 3,983 | 18.72 | 28.67 | 26.82 | +9.94 |
| Summer | 1,565 | 16.67 | 30.16 | 27.11 | +13.49 |
| Fall | 784 | 17.88 | 27.57 | 26.97 | +9.69 |
| Winter | 1,567 | 18.28 | 30.65 | 29.03 | +12.37 |

Each season holds only one to five test scenes (fall is a single scene), so these numbers mostly reflect differences between scenes, not seasons. Scene means range from 26.2 dB (summer scene 119) to 34.1 dB (summer scene 73). Spring sits below the overall mean mainly because of scene 44 (Section 7).

### Examples

![Examples and failure cases](../results/run1/test/examples.png)

Figure 2. One example per coverage bin (rows 1–5) and the three lowest-PSNR test patches (rows 6–8). Columns: radar VV, cloudy input, raw reconstruction, cloud-weighted reconstruction, clear target, s2cloudless map, predicted cloud map.

The model removes partial cloud over farmland and recovers field patterns (row 2), and produces a plausible image even under 97% cloud, mostly from the radar (row 5). Its own cloud map closely follows the s2cloudless masks.

## 7. Discussion

### Why the cloud-weighted output is worse

We expected that keeping clear pixels untouched would help. Instead it costs 1.9 dB overall and beats the raw output on only 868 patches (11%).

Table 4. Error on cloudy and clear pixels, and on NDVI.

| Output | MAE, cloudy pixels | MAE, clear pixels | NDVI MAE |
|---|---|---|---|
| Cloudy input | 0.1448 | 0.0403 | 0.1924 |
| Raw | 0.0282 | 0.0246 | 0.1193 |
| Cloud-weighted | 0.0328 | 0.0337 | 0.1207 |

Even pixels that s2cloudless calls clear differ from the target (MAE 0.040), because the two images were taken on different dates: thin haze, lighting and changes on the ground all separate them. The model corrects these differences too, and passing the input through brings them back. The cloud map also limits the blend: it is learned from s2cloudless, which works on a coarse grid, so the blend shows blocky edges (row 5 of Figure 2). The gap shrinks as cover rises, from 3.2 dB at 0–20% to 0.6 dB at 80–100%, because more of the image comes from the model either way. The cloud-weighted output may still be preferable when untouched clear pixels matter more than average error, but the raw output is our headline result.

### Failure cases

Only 41 patches get worse than the cloudy input, and 25 of them come from one scene, spring scene 44, which also holds the three lowest-PSNR patches (17.3–17.4 dB, rows 6–8 of Figure 2). In these patches the cloudy image shows green, partly flooded fields, while the clear target shows the same fields as bare brown soil. The ground changed between the two dates. The model reconstructs the scene as it looked under the clouds, which is arguably right, but the metric compares against the later date. Most other regressions have almost no cloud (34 of the 41 are under 30% cover): there the input is already close to the target, and a small correction error can make it worse. These are limits of a benchmark with one target date more than errors in cloud removal.

### Training and checkpoint choice

![Training curves](../results/run1/training.png)

Figure 3. Training L1, cloud BCE and validation PSNR against training hours, with the selected epoch marked.

Training L1 falls throughout the 18 hours. The cloud BCE levels off at about 0.31 within the first hour; its targets are soft probabilities, so its minimum is above zero. Validation PSNR peaks at 29.50 dB at epoch 17, about 5 hours in, then drifts down to 29.22 dB by the end, so the model starts to overfit the training scenes while its training loss keeps falling.

Table 5. Raw test results for three checkpoints.

| Epoch | Validation PSNR | Test PSNR | SSIM | MAE | SAM |
|---|---|---|---|---|---|
| **17 (selected)** | 29.50 | 29.25 | 0.889 | 0.0269 | 8.27 |
| 42 | 29.37 | 29.20 | 0.892 | 0.0270 | 8.13 |
| 61 | 29.22 | 29.18 | 0.893 | 0.0269 | 8.07 |

The later checkpoints lose 0.05–0.07 dB of PSNR but gain SSIM and SAM, so choosing by validation PSNR favours average pixel error over structure and spectral shape. We report epoch 17 because it was chosen on validation before looking at the test set. The early peak also suggests a shorter training budget might do as well, though the learning-rate schedule depends on the budget, so this would need its own run.

### Limitations

- One training run with one seed, so there are no error bars. The checkpoint comparison suggests that differences under about 0.1 dB are within noise.
- Our test set has 7,899 patches, not 7,893, and the published methods used an earlier dataset version, so the comparison with them is indicative only.
- There is no shadow mask. Cloud shadows count as clear in the cloud-weighted output and in the cloudy/clear pixel split.
- The checkpoint is chosen on PSNR alone.
- The benchmark has one target date per patch, so changes on the ground count as errors.

## 8. Conclusion

A compact radar-guided U-Net, trained from scratch for 18 hours on one GPU, removes clouds from Sentinel-2 images well enough to pass both goals of our proposal: 29.25 dB PSNR on the official SEN12MS-CR test scenes, against 24.73 dB for Simulation-Fusion GAN and 27.76 dB for DSen2-CR on the published reference numbers. Its advantage over the cloudy input grows with cloud cover, to 13.4 dB on images that are 80–100% cloudy, which shows that the radar carries the hardest cases. Two findings matter for how such models are used and judged. First, keeping the input's apparently clear pixels makes results worse, because those pixels are not the target either. Second, the worst failures come from real changes on the ground between the cloudy and clear dates, which a single-date benchmark counts as errors. Natural next steps are several seeds for error bars, selecting checkpoints on more than PSNR, a sharper cloud map with a shadow mask, and evaluating against more than one clear date.

## References

[verify every entry before submission; entries marked "verify" could not be confirmed from the repository]

- Bermudez, J. D., Happ, P. N., Oliveira, D. A. B., Feitosa, R. Q. (2018). SAR to optical image synthesis for cloud removal with generative adversarial networks. *ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences*.
- Ebel, P., Meraner, A., Schmitt, M., Zhu, X. X. (2021). Multisensor data fusion for cloud removal in global and all-season Sentinel-2 imagery. *IEEE Transactions on Geoscience and Remote Sensing*, 59(7).
- Ebel, P., Sainte Fare Garnot, V., Schmitt, M., Wegner, J. D., Zhu, X. X. (2023). UnCRtainTS: Uncertainty quantification for cloud removal in optical satellite time series. *CVPR Workshops*.
- Enomoto, K., et al. (2017). Filmy cloud removal on satellite imagery with multispectral conditional generative adversarial nets. *CVPR Workshops*.
- Gao, J., Yuan, Q., Li, J., Zhang, H., Su, X. (2020). Cloud removal with fusion of high resolution optical and SAR images using generative adversarial networks. *Remote Sensing*, 12(1).
- Grohnfeldt, C., Schmitt, M., Zhu, X. X. (2018). A conditional generative adversarial network to fuse SAR and multispectral optical data for cloud removal from Sentinel-2 images. *IGARSS*.
- Huang, et al. (2024). ACA-Net. [verify: full entry on the benchmark page]
- King, M. D., Platnick, S., Menzel, W. P., Ackerman, S. A., Hubanks, P. A. (2013). Spatial and temporal distribution of clouds observed by MODIS onboard the Terra and Aqua satellites. *IEEE Transactions on Geoscience and Remote Sensing*, 51(7). [verify the two-thirds figure]
- Kruse, F. A., et al. (1993). The spectral image processing system (SIPS): interactive visualization and analysis of imaging spectrometer data. *Remote Sensing of Environment*, 44.
- Liu, et al. (2025). EMRDM. [verify: full entry on the benchmark page]
- Loshchilov, I., Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Meraner, A., Ebel, P., Zhu, X. X., Schmitt, M. (2020). Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion. *ISPRS Journal of Photogrammetry and Remote Sensing*, 166.
- Pan, H. (2020). Cloud removal for remote sensing imagery via spatial attention generative adversarial network. *arXiv*.
- Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*.
- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*.
- Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P. (2004). Image quality assessment: from error visibility to structural similarity. *IEEE Transactions on Image Processing*, 13(4).
- Wu, Y., He, K. (2018). Group normalization. *ECCV*.
- Xu, F., et al. (2022). GLF-CR: SAR-enhanced cloud removal with global–local fusion. *ISPRS Journal of Photogrammetry and Remote Sensing*. [verify]
- Zhang, et al. (2026). ECRformer. [verify: full entry on the benchmark page]
- Zou, et al. (2024). DiffCR. [verify: full entry on the benchmark page]
- Zupanc, A. (2017). Improving cloud detection with machine learning. Sentinel Hub blog (s2cloudless). [verify]
