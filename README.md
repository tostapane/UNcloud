# UNcloud

Cloud removal on SEN12MS-CR: a U-Net that takes a cloudy Sentinel-2 image plus Sentinel-1 radar and predicts the clear image.

- `overview.md`: plain-language explanation of the data, s2cloudless, model size and losses
- `TEAM.md`: who does what, interfaces between parts, order of work
- `data.md`: data model (files, scaling, validity, split)
- `TODO.md`: architecture and data decisions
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

A matched real slice for local checks (the original `data/slice` is unpaired):

```bash
uv run python scripts/prepare_slice.py --root <raw> --out data/matched-slice --samples 64 --scenes 4
uv run python scripts/check_slice.py data/matched-slice
```

Keep the raw data and `<derived>` on the cloud volume, and download/extract one archive at a time (`download.sh` does this).

```python
from dataset import SEN12MSCR
train = SEN12MSCR("<derived>/index.csv", root="<raw>", split="train", augment=True)
```

## Changing dependencies

Edit `pyproject.toml` (or use `uv add <pkg>`), then regenerate both files:

```bash
uv lock
uv export --no-hashes -o requirements.txt
```

Commit `pyproject.toml`, `uv.lock` and `requirements.txt` together.
