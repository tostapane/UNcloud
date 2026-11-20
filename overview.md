# How the model works: data, s2cloudless, size, losses

## What s2cloudless is and why we need it

SEN12MS-CR gives us, for each location, a cloudy image, a clear image and a radar image. **It does not tell us which pixels are cloudy.**

s2cloudless is a small, freely available cloud detector made for Sentinel-2. Given a cloudy image, it outputs a probability between 0 and 1 for each pixel: "how likely this pixel is cloud". We run it **once, before training**, on every cloudy image, and save the result as a small mask file.

We use those masks for three things:

1. **Teaching the model where the clouds are.** The model has a second output that predicts a cloud map, and the s2cloudless masks are its training target.
2. **Leaving clear pixels untouched.** At test time, the model's own predicted cloud map decides where to use the prediction and where to keep the original pixels. Where there's no cloud, the output is exactly the input, so the model can't damage parts of the image that were fine.
3. **Reporting results by cloud cover**, as promised in the proposal. Each image gets a coverage percentage, so we can report results separately for images 0–20% cloudy, 20–40%, and so on, and compare cloudy pixels against clear ones.

s2cloudless is **not** an input to the model. It is only used as a training label and for evaluation.

## What the model receives

Each training example is a 256 × 256 pixel patch (about 2.5 × 2.5 km on the ground) with **15 channels stacked together**:

| Channels | What they are | Why |
|---|---|---|
| 13 | The **cloudy optical image**: all Sentinel-2 bands, from visible light to infrared | The real colours wherever the clouds are thin or absent |
| 2 | The **radar image** (two polarisations, VV and VH) | Radar passes through clouds, so it shows the ground shapes under thick cloud, but not colour |

All values are scaled to the range 0–1. During training, each patch is randomly flipped or rotated, because a field rotated by 90° is still a valid field.

**What it must output:** the **clear image**, all 13 bands.

**How much data:** about 122,000 patches across 175 locations worldwide, all four seasons:

- about 107,000 for training;
- about 7,000 for validation (choosing the best checkpoint);
- 7,893 for the official test.

The exact numbers come out of `build_index`. Test and validation locations are geographically separate from training ones.

## The model and its size

A **U-Net**:

- It shrinks the image step by step (256 → 128 → 64 → 32 → 16 pixels) to understand the wider context, such as "this is a field next to a river".
- It then expands it back to full size to produce sharp detail.
- Skip connections pass fine detail directly from the shrinking half to the expanding half.

Three design choices:

- **It predicts a correction, not a whole image.** Output = cloudy input + correction. At the start of training the correction is zero, so the model begins by copying the input and only learns what to change. This trick is also used by DSen2-CR and GLF-CR.
- **Two outputs.** Head 1 is the 13-band correction. Head 2 is a one-channel cloud map.
- **Attention at the two smallest sizes** (32 × 32 and 16 × 16). It lets every part of the image look at every other part, which helps fill large cloud holes.

**Size: about 65 million parameters.** This is an estimate; we'll get the exact number once `model.py` is written. For comparison, DSen2-CR has about 19 million.

## The losses: what the model is trained to minimise

| Loss | Compares | Weight | Purpose |
|---|---|---|---|
| **L1** | Predicted clear image vs real clear image, all 13 bands | 1 | The main goal: get every pixel's value right |
| **Cross-entropy** | Predicted cloud map vs s2cloudless mask | 0.01 | A side task: learn where the clouds are |

**L1** is the average absolute difference between predicted and real pixel values. It is the standard choice for this task (GLF-CR uses it), and the MAE metric in the benchmark is the same quantity, so we optimise what we report.

**Cross-entropy** is the standard loss for "yes/no per pixel" predictions. Its small weight (0.01) keeps it as a helper: it teaches the model to notice clouds without pulling attention away from the main goal.

Pixels with no valid data are left out of both losses, so the model isn't trained to reproduce blank pixels:

- blank pixels in the clear target are excluded from L1;
- blank pixels in the cloudy input are excluded from the cloud loss.

## What we get out at test time

1. **Raw prediction:** the model's full clear image.
2. **Faithful prediction:** the raw prediction where the model thinks there is cloud, the original pixels everywhere else.
3. **Cloud map:** the model's own cloud estimate.

Each test image is predicted 8 times (flipped and rotated) and the results are averaged, which makes the output slightly more accurate at no training cost.

All of these are scored with the benchmark's metrics (PSNR, SSIM, SAM, MAE) on the official test set. The comparison points are a "do nothing" baseline (the cloudy image itself) and the published numbers for Simulation-Fusion GAN (PSNR 24.73) and DSen2-CR (27.76).
