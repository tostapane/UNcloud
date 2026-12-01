# Run 1 results

The validation-selected checkpoint was epoch 17. Its raw reconstruction scored **29.25 dB PSNR** versus **18.14 dB** for the cloudy input. Evaluation used eight-view test-time augmentation on **7,899 patches from the 10 official test scenes**. The dataset paper lists 7,893 patches. Treat published scores, including DSen2-CR at 27.76 dB, as reference values. [Dataset paper](https://elib.dlr.de/138015/1/09211498.pdf#page=5) · [Benchmark](https://patricktum.github.io/cloud_removal/sen12mscr/)

## `scripts/results.py`

Read [the saved run files](results/run1/) and write `results.json` with these sections.

- **Overall, by cloud coverage, by season** — PSNR, SSIM, MAE and SAM for cloudy input, raw reconstruction and cloud-weighted reconstruction. Read `paired_mean` and `paired_n` from `test/summary.csv` so the methods use the same patches. Include the patch count for each group and the raw PSNR gain over cloudy input, in dB.
- **Diagnostics** — Overall cloudy-pixel MAE, clear-pixel MAE and NDVI MAE. Join the two per-image CSVs by `id` to count improvements and regressions in raw PSNR, and list the three lowest raw PSNR cases with their IDs, coverage and baseline scores.
- **Checkpoints** — Report the selected epoch and validation PSNR from `log.csv`, matching the checkpoint step in `test/summary.csv`. List the raw test metrics for epochs 17, 42 and 61, with epoch 17 marked as the checkpoint selected on validation.
- **Published references** — Record the full benchmark table below with the benchmark link. These come from different loaders and protocols, so label them as reference values, not a like-for-like comparison. The proposal's goals were to beat Simulation-Fusion GAN and to reach DSen2-CR.

| Method | MAE ↓ | SAM ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|---|
| McGAN (Enomoto et al., 2017) | 0.048 | 15.676 | 25.14 | 0.744 |
| SAR-Opt-cGAN (Grohnfeldt et al., 2018) | 0.043 | 15.494 | 25.59 | 0.764 |
| SAR2OPT (Bermudez et al., 2018) | 0.042 | 14.788 | 25.87 | 0.793 |
| SpA GAN (Pan, 2020) | 0.045 | 18.085 | 24.78 | 0.754 |
| Simulation-Fusion GAN (Gao et al., 2020) | 0.045 | 16.633 | 24.73 | 0.701 |
| DSen2-CR (Meraner et al., 2020) | 0.031 | 9.472 | 27.76 | 0.874 |
| GLF-CR (Xu et al., 2022) | 0.028 | 8.981 | 28.64 | 0.885 |
| UnCRtainTS L2 (Ebel et al., 2023) | 0.027 | 8.320 | 28.90 | 0.880 |
| ACA-Net (Huang et al., 2024) | 0.025 | 7.770 | 29.78 | 0.896 |
| DiffCR (Zou et al., 2024) | 0.019 | 5.821 | 31.77 | 0.902 |
| EMRDM (Liu et al., 2025) | 0.018 | 5.267 | 32.14 | 0.924 |
| ECRformer-Light (Zhang et al., 2026) | 0.018 | 5.026 | 32.75 | 0.920 |
| ECRformer (Zhang et al., 2026) | 0.016 | 4.693 | 33.37 | 0.932 |

## `scripts/figures.py`

Read `results.json` and `log.csv`. Save two PNGs.

- **`training.png`** — Training L1 and cloud BCE as separate curves, plus validation PSNR, all against elapsed training hours. Mark the selected epoch on the validation curve.
- **`psnr_by_coverage.png`** — Mean PSNR for the three outputs across the five coverage bins, with patch counts. Use the same values as `results.json`.

Use the existing [example sheet](results/run1/test/examples.png) for visual examples and failure cases.

## GitHub files

Version `results/run1/` with the run settings, training log, primary test CSVs and example sheet, and the two later checkpoint summaries. The full run directory, weights, dataset and archives stay local.
