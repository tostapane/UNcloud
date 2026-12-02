## Main results (test, 7,899 patches, 10 scenes, 8-view TTA)

| Method | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | SAM (°) ↓ |
|---|---|---|---|---|
| Ours: raw reconstruction | 29.25 | 0.889 | 0.0269 | 8.27 |
| Ours: cloud-weighted reconstruction | 27.33 | 0.856 | 0.0326 | 9.27 |
| Ours: cloudy input | 18.14 | 0.659 | 0.1167 | 13.37 |
| McGAN (Enomoto et al., 2017)* | 25.14 | 0.744 | 0.048 | 15.68 |
| SAR-Opt-cGAN (Grohnfeldt et al., 2018)* | 25.59 | 0.764 | 0.043 | 15.49 |
| SAR2OPT (Bermudez et al., 2018)* | 25.87 | 0.793 | 0.042 | 14.79 |
| SpA GAN (Pan, 2020)* | 24.78 | 0.754 | 0.045 | 18.09 |
| Simulation-Fusion GAN (Gao et al., 2020)* | 24.73 | 0.701 | 0.045 | 16.63 |
| DSen2-CR (Meraner et al., 2020)* | 27.76 | 0.874 | 0.031 | 9.47 |
| GLF-CR (Xu et al., 2022)* | 28.64 | 0.885 | 0.028 | 8.98 |
| UnCRtainTS L2 (Ebel et al., 2023)* | 28.90 | 0.880 | 0.027 | 8.32 |
| ACA-Net (Huang et al., 2024)* | 29.78 | 0.896 | 0.025 | 7.77 |
| DiffCR (Zou et al., 2024)* | 31.77 | 0.902 | 0.019 | 5.82 |
| EMRDM (Liu et al., 2025)* | 32.14 | 0.924 | 0.018 | 5.27 |
| ECRformer-Light (Zhang et al., 2026)* | 32.75 | 0.920 | 0.018 | 5.03 |
| ECRformer (Zhang et al., 2026)* | 33.37 | 0.932 | 0.016 | 4.69 |

\* Published on the [benchmark](https://patricktum.github.io/cloud_removal/sen12mscr/). Reference values only: different loaders, dataset version and protocol, not a like-for-like comparison. Proposal goals: beat Simulation-Fusion GAN, reach DSen2-CR.

## By cloud coverage (PSNR dB / SSIM)

| Coverage | n | Cloudy input | Raw | Cloud-weighted | Raw gain (dB) |
|---|---|---|---|---|---|
| [0.0,0.2) | 1,263 | 26.77 / 0.864 | 31.66 / 0.933 | 28.49 / 0.888 | +4.89 |
| [0.2,0.4) | 870 | 21.01 / 0.771 | 30.91 / 0.921 | 27.14 / 0.868 | +9.90 |
| [0.4,0.6) | 1,140 | 18.46 / 0.696 | 30.21 / 0.905 | 27.15 / 0.856 | +11.74 |
| [0.6,0.8) | 1,419 | 17.14 / 0.645 | 28.83 / 0.883 | 27.06 / 0.847 | +11.69 |
| [0.8,1.0] | 3,207 | 14.30 / 0.541 | 27.69 / 0.859 | 27.11 / 0.844 | +13.39 |

## By season (PSNR dB / SSIM)

| Season | n | Cloudy input | Raw | Cloud-weighted | Raw gain (dB) |
|---|---|---|---|---|---|
| spring | 3,983 | 18.72 / 0.681 | 28.67 / 0.893 | 26.82 / 0.861 | +9.94 |
| summer | 1,565 | 16.67 / 0.636 | 30.16 / 0.893 | 27.11 / 0.849 | +13.49 |
| fall | 784 | 17.88 / 0.636 | 27.57 / 0.855 | 26.97 / 0.833 | +9.69 |
| winter | 1,567 | 18.28 / 0.638 | 30.65 / 0.890 | 29.03 / 0.863 | +12.37 |

## Diagnostics

| Output | MAE cloudy px | MAE clear px | NDVI MAE |
|---|---|---|---|
| Cloudy input | 0.1448 | 0.0403 | 0.1924 |
| Raw reconstruction | 0.0282 | 0.0246 | 0.1193 |
| Cloud-weighted reconstruction | 0.0328 | 0.0337 | 0.1207 |

Raw PSNR beats the cloudy input on 7,858 of 7,899 patches and is worse on 41.

| Lowest raw PSNR | Coverage | Raw PSNR | Cloudy PSNR |
|---|---|---|---|
| ROIs1158_spring_44_p196 | 22% | 17.27 | 20.21 |
| ROIs1158_spring_44_p195 | 36% | 17.27 | 19.52 |
| ROIs1158_spring_44_p39 | 75% | 17.44 | 12.61 |

## Checkpoints (raw output, test)

| Epoch | Val PSNR (dB) | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | SAM (°) ↓ |
|---|---|---|---|---|---|
| 17 (selected) | 29.50 | 29.25 | 0.889 | 0.0269 | 8.27 |
| 42 | 29.37 | 29.20 | 0.892 | 0.0270 | 8.13 |
| 61 | 29.22 | 29.18 | 0.893 | 0.0269 | 8.07 |
