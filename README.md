# UNcloud

Cloud removal on SEN12MS-CR: a U-Net that takes a cloudy Sentinel-2 image plus Sentinel-1 radar and predicts the clear image.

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

## Run the submitted model

The submission includes the U-Net architecture in `model.py`, the trained weights in `demo/best.pt`, and ten test images in `demo/`. From the repository root, run:

```bash
uv run python predict.py           # 1-2 minutes on CPU; --fast for one pass per image
```

For each image, `predictions/` gets a PNG (radar | cloudy photo | our output | real clear photo | predicted cloud map, with PSNR and SSIM), our 13-band output as a GeoTIFF, and `summary.csv` with PSNR, SSIM, MAE and SAM. The scores use the same code as `evaluate.py`.

The ten demo images come from winter 108, spring 106 and summer 119. To predict with your own trained model and dataset, run `uv run python predict.py --root <raw> --index <derived>/index.csv --checkpoint <run>/best.pt --n 10`.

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
    --out results/run1 --final-eval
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
uv run python evaluate.py --root <raw> --index <derived>/index.csv --split test --out results/standalone \
    --checkpoint <run>/best.pt --tta
```

## Results

After training with `--out results/run1 --final-eval`, use the new log and test CSVs to generate tables and plots:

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
