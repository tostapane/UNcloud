# UNcloud

Cloud removal on SEN12MS-CR: a U-Net that takes a cloudy Sentinel-2 image plus Sentinel-1 radar and predicts the clear image.

- `overview.md`: plain-language explanation of the data, s2cloudless, model size and losses
- `data.md`: data model (files, scaling, validity, split)
- `evaluation.md`: metrics, per-image CSVs and summary written by `evaluate.py`
- `results/run1/`: run 1 settings, training log, test CSVs and report tables
- `config.py`: shared constants

## Setup

Python 3.12. Pick one:

```bash
# uv (recommended)
uv sync

# venv + pip
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# conda
conda create -n uncloud python=3.12
conda activate uncloud
pip install -r requirements.txt
```

`uv.lock` pins exact versions; `requirements.txt` is generated from it for non-uv users.

On macOS, s2cloudless needs OpenMP: `brew install libomp`.

## Quick demo (no dataset download)

`demo/` holds the trained model (`best.pt`, 44 MB) and 10 test images, so the model runs on a laptop:

```bash
uv run python predict.py           # 1-2 minutes on CPU; --fast for one pass per image
```

For each image, `predictions/` gets a PNG (radar | cloudy photo | our output | real clear photo | predicted cloud map, with PSNR and SSIM), our 13-band output as a GeoTIFF, and `summary.csv` with PSNR, SSIM, MAE and SAM. The scores use the same code as `evaluate.py` and match `results/run1/test/model_per_image.csv`.

The 10 images were picked at random (seed 0) from three of the ten test scenes: winter 108, spring 106 and summer 119. The full archives are 8-49 GB each, and these three scenes come early in theirs, so `scripts/fetch_demo.py` can stream them and keep only the chosen files. With the full dataset, `predict.py --root <raw> --index <derived>/index.csv --n 10` picks 10 random images from the whole test set.

Data: SEN12MS-CR, Ebel et al., "Multisensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery", IEEE TGRS 2020 ([dataset](https://mediatum.ub.tum.de/1554803), CC-BY). Contains Copernicus Sentinel data.

## Data pipeline

```bash
scripts/download.sh                                   # SEN12MS-CR into data/raw (DEST=... to change)
uv run python scripts/build_index.py --root <raw> --out <derived> --workers 32   # masks + index.csv
uv run pytest                                         # tests on fake data, no download needed
```

- A full run needs all four seasons extracted (`.done` markers from `download.sh`) and exactly the 175 official scenes (`scripts/scenes.json`). Patches missing a modality are left out and listed in `missing_triplets.csv`. The summary warns if the test count differs from the paper's 7,893.
- Re-running skips finished scenes. If you change the s2cloudless settings, delete `<derived>` first.
- `--allow-partial` accepts a subset (slices, tests).
- Watch the first few minutes for speed and `htop` for memory (about 0.5 GB per worker).

Keep the raw data and `<derived>` on the cloud volume, and download/extract one archive at a time (`download.sh` does this).

```python
from dataset import SEN12MSCR
train = SEN12MSCR("<derived>/index.csv", root="<raw>", split="train", augment=True)
```

## Training and final evaluation

Keep the input data and the run directory on a persistent volume.

```bash
uv run python train.py --root /volume/raw --index /volume/derived/index.csv \
    --out /volume/run1 --final-eval
```

The run folder gets `best.pt`, `latest.pt`, `log.csv`, the index snapshot, and `run.json` with the run settings.
When training finishes, the command evaluates `best.pt` and writes the test CSVs and `examples.png` under `test/`.
Final evaluation adds to the training wall time. If the run is interrupted, repeat the command with `--resume`.
If training already finished, this refreshes the test outputs from the saved weights.

## Standalone evaluation

```bash
uv run python scripts/fetch_upstream_metrics.py      # official metric code into .cache/, for the comparison test
uv run python evaluate.py --index <derived>/index.csv --list-splits
uv run python evaluate.py --root <raw> --index <derived>/index.csv --split test --out results/baseline
uv run python evaluate.py --root <raw> --index <derived>/index.csv --split test --out results/run1 \
    --checkpoint <run>/best.pt --tta
```

## Results

Run 1 (epoch 17, chosen on validation PSNR) scores **29.25 dB PSNR** on the 7,899 test patches with eight-view test-time augmentation; the cloudy input scores 18.14 dB. Published scores, such as DSen2-CR at 27.76 dB, come from other loaders and are reference values only. Full tables: [`results/run1/tables.md`](results/run1/tables.md).

```bash
uv run python scripts/results.py --run results/run1    # results.json and tables.md from the saved CSVs and log
uv run python scripts/figures.py --run results/run1    # training.png and psnr_by_coverage.png
```

## Changing dependencies

Edit `pyproject.toml` (or use `uv add <pkg>`), then regenerate both files:

```bash
uv lock
uv export --no-hashes -o requirements.txt
```

Commit `pyproject.toml`, `uv.lock` and `requirements.txt` together.
