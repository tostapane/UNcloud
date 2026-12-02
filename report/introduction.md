# Introduction (draft, section D)

## The problem

Optical satellites such as Sentinel-2 image the whole land surface every few days in 13 spectral bands. These images are used to monitor crops, forests, water and urban growth. Clouds get in the way: at any moment roughly two thirds of the Earth is cloud-covered [King et al., 2013 — verify before submission]. Many acquisitions are partly or fully unusable, and in persistently cloudy regions and seasons, clear views can be weeks apart. Cloud removal tries to recover what the ground looked like under the clouds, so that more of the archive becomes usable.

From a single optical image the task is underdetermined. Under thin cloud or haze the surface is still partly visible and can be corrected. Under thick cloud the optical signal carries no information about the ground at all. Radar helps here. Sentinel-1 is a synthetic aperture radar that sees through clouds and records surface structure such as field boundaries, rivers, roads and buildings. It does not record colour or spectral reflectance. Combining the two gives a model the geometry from radar and whatever spectral information leaks through the clouds.

## Dataset and task

We use **SEN12MS-CR** (Ebel et al., 2020), the standard benchmark for radar-assisted cloud removal. It holds 122,218 co-registered sets of three 256 × 256 patches from 175 locations worldwide, covering all four seasons:

- a **cloudy** Sentinel-2 image (13 bands);
- a **clear** Sentinel-2 image of the same place, taken at a different date and used as the target;
- a **Sentinel-1** radar image (VV and VH polarisations).

The task is to predict the clear image from the cloudy image and the radar. Results are scored on the 10 official test scenes with PSNR, SSIM, SAM and MAE over all 13 bands.

## Related work

Early approaches used conditional GANs to translate radar, or radar plus cloudy optical, into a clear image, for example McGAN, SAR-Opt-cGAN, SAR2OPT and Simulation-Fusion GAN. They reach about 24.7–25.9 dB PSNR on the benchmark. **DSen2-CR** (Meraner et al., 2020) replaced the GAN with a deep residual CNN that fuses radar and optical input and predicts a correction to the cloudy image. It reached 27.76 dB and became the common reference. Later work added global context and better fusion: GLF-CR (Xu et al., 2022) and ACA-Net (Huang et al., 2024). UnCRtainTS (Ebel et al., 2023) also predicts per-pixel uncertainty. The current best results come from diffusion models (DiffCR, EMRDM) and transformers (ECRformer), at 31.8–33.4 dB, with much larger models and training budgets.

## Our approach and goals

We train a **radar-guided residual U-Net** from scratch, with about 11.4 million parameters (DSen2-CR has about 18.9 million: 16 residual blocks of 256 channels in the authors' implementation, github.com/ameraner/dsen2-cr). Three design choices shape it:

- It predicts a **correction** to the cloudy image instead of a whole new image, as DSen2-CR and GLF-CR do. Its last layer starts at zero, so training begins from "copy the input".
- A **self-attention** block at the smallest resolution lets the model use context from across the patch to fill large cloud gaps.
- A second output predicts a **cloud map**, trained against masks from the s2cloudless detector. At test time the blend gives the cloudy input more weight where predicted cloud probability is low.

Our proposal set two goals: beat Simulation-Fusion GAN (24.73 dB) and reach DSen2-CR (27.76 dB).

## Contributions

- A compact model that reaches **29.25 dB PSNR** on the official test scenes after 18 hours on a single GPU. That clears both proposal goals on the published reference numbers.
- A **leak-free data split**. The official loader matches scene names by substring, which puts 6 test and 3 validation scenes into training. We match exact names. Our 10 test scenes are the same as in DSen2-CR's published split file.
- An **evaluation** that reimplements the benchmark's official metrics, checked against the original code. We report results overall, by cloud cover and by season, alongside a no-model baseline.
- An **analysis** of how cloud weighting affects reconstruction and how changes between acquisitions may contribute to errors in the lowest-scoring patches.

## Outline

Section A describes the dataset, preprocessing and training. Section B describes the model. Section C describes the evaluation protocol. The Results and Discussion section presents and analyses the results, and the conclusion summarises them.
