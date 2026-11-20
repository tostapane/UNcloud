# Data model

What the data part produces and what every other part of the project can rely on.
Code: `scripts/build_index.py` (run once), `dataset.py` (loader), `tests/test_pipeline.py` (`uv run pytest`).

## Raw files (as downloaded)

- Dataset: SEN12MS-CR, 122,218 samples, each a triplet of radar, cloudy optical and clear optical, all 256×256.
- Layout: `ROIs1158_spring_s1/s1_106/ROIs1158_spring_s1_106_p30.tif`; partners are `ROIs1158_spring_s2/s2_106/ROIs1158_spring_s2_106_p30.tif` and `ROIs1158_spring_s2_cloudy/s2_cloudy_106/ROIs1158_spring_s2_cloudy_106_p30.tif`.
- Seasons: `ROIs1158_spring`, `ROIs1868_summer`, `ROIs1970_fall`, `ROIs2017_winter`.
- Radar file: 2 bands, float32, dB, order VV, VH (confirmed on the slice: VH is about 6 dB darker).
- Optical files: 13 bands, uint16, top-of-atmosphere reflectance × 10000, order B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B10, B11, B12. Cloudy images exceed 10000 on bright clouds.
- Uncompressed GeoTIFFs, each scene in its own UTM zone, the three files of a patch on the same grid.
- Neighbouring patches overlap by 50% (128 px stride). Patch numbers have gaps (patches removed by the authors).
- The clear images are cloud-free mosaics checked by hand; we treat them as cloud-free (s2cloudless found 0% on all 126 slice targets).

## Files we create

All under one output folder (`--out`):

- `masks/<scene>/<radar file name>`: s2cloudless cloud probability of the cloudy image, uint8 (0–255), one per sample.
- `index/<scene>.csv`: one per finished scene, written last, so an interrupted run resumes.
- `index.csv`: all scenes merged.
- `missing_triplets.csv`: patches missing a modality, left out of the index.

## Index row

| Column | Meaning |
|---|---|
| `id` | Season, scene number, patch number, e.g. `ROIs1158_spring_106_p30` |
| `split` | train, val or test |
| `s1`, `s2`, `s2_cloudy` | Paths relative to the raw folder |
| `mask` | Path relative to the folder of `index.csv` |
| `coverage` | Fraction of cloudy pixels |
| `invalid_s1` | Fraction of radar pixels that are NaN or infinite in any band |
| `invalid_s2`, `invalid_s2_cloudy` | Fraction of optical pixels with all 13 bands 0 |
| `anyzero_s2`, `anyzero_s2_cloudy` | Fraction of optical pixels with any band 0 (to decide the validity rule) |

Coverage uses the s2cloudless settings of the official loader: threshold 0.4, averaging 4, dilation 2, all bands. A fully blank cloudy image gets probability 1, as in the official loader.

## Sample (what the loader returns)

`SEN12MSCR(index_csv, root, split, augment=False)`

| Field | Shape | Type | Range |
|---|---|---|---|
| `cloudy` | 13 × 256 × 256 | float32 | [0, 1] |
| `radar` | 2 × 256 × 256 | float32 | [0, 1] |
| `clear` | 13 × 256 × 256 | float32 | [0, 1] |
| `cloud_prob` | 1 × 256 × 256 | float32 | [0, 1] |
| `valid` (target validity) | 1 × 256 × 256 | bool | — |
| `coverage` | scalar | float32 | [0, 1] |
| `id` | string | — | — |

Augmentation (training only): a random flip and 90° rotation, the same for every image field.

## Scaling

- Optical: clip to [0, 10000], divide by 10000.
- Radar: clip VV to [−25, 0] and VH to [−32.5, 0], then rescale each to [0, 1].
- Invalid values: fill with 0 after scaling.

The radar ranges are the ones used by DSen2-CR and GLF-CR. The official loader's default clips both channels to [−25, 0]. Metrics are computed on the optical bands only, so this does not affect comparability.

## Validity

- Optical pixel: invalid if all 13 bands are exactly 0. This rule is provisional, see "Left for the full data".
- Radar pixel: invalid if it was NaN or infinite before filling.
- L1 loss: pixels where the clear image is invalid are excluded, using `valid`.
- Cloud cross-entropy: pixels where the cloudy input is blank are excluded, because s2cloudless output is meaningless there. This is computed in the loss from the cloudy tensor (`cloudy.sum(0) == 0` per sample), with no extra field.
- Training drops samples with `invalid_s2 > MAX_INVALID_TARGET` (`config.py`, provisional 0.5). Validation and test keep every sample, so the test set stays identical to the official one.

## Split

The official scene lists, matched by exact folder name: 155 training scenes, 10 validation, 10 test (lists in `scripts/scenes.json`, loaded by `config.py`).

- Training is every scene in neither list. It equals the 155-scene list in the official loader (`SEN12MSCR` class in `data/dataLoader.py` of the UnCRtainTS repository).
- Exact matching is deliberate. The official loader filters by substring, so its training entry `s1_1` also matches `s1_106`, `s1_123` and `s1_140`, which puts 6 test scenes and 3 validation scenes into training. We do not reproduce that.
- DSen2-CR's published split uses exactly the same 10 test scenes (with no leak), so its benchmark numbers are on our test scenes. It was made on an earlier version of the dataset, so patch counts differ slightly.
- Full runs require exactly the 175 scenes in `scripts/scenes.json`. Patches missing a modality are left out and listed in `missing_triplets.csv`.
- Check: the SEN12MS-CR paper gives 7,893 test patches; the summary warns if ours differs.
- The original local slice is unpaired (radar/clear scene 1, cloudy scene 15). `prepare_slice.py` makes a matched one from the full download.

## Model interface

- Input: 15 channels, optical at 0–12 and radar at 13–14.
- Output: 13 optical bands in the same order, plus 1 cloud channel.
- Band indices: RGB is 3, 2, 1. NDVI uses 7 (B8) and 3 (B4).

## Left for the full data (from the `build_index.py` summary)

- Optical no-data pattern (all bands 0 vs any band 0): decides the optical validity rule. The slice has no zero pixels at all.
- The "mostly invalid" threshold (`MAX_INVALID_TARGET`).
- Whether a validity input channel is needed.
- Scene counts 155 / 10 / 10 and the test count against 7,893.
