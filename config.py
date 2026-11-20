"""Constants shared by data, model and evaluation. See data.md."""

import json
from pathlib import Path

PATCH = 256

SEASONS = ["ROIs1158_spring", "ROIs1868_summer", "ROIs1970_fall", "ROIs2017_winter"]

# Optical (Sentinel-2): 13 bands, in file order.
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
S2_CLIP = (0, 10000)  # clip, then divide by 10000
RGB = [3, 2, 1]  # B4, B3, B2
NIR, RED = 7, 3  # B8, B4 (for NDVI)

# Radar (Sentinel-1): 2 bands in dB, in file order.
S1_BANDS = ["VV", "VH"]
S1_CLIP = [(-25.0, 0.0), (-32.5, 0.0)]  # clip, then rescale each to [0, 1]

# Model interface: input is optical (0-12) then radar (13-14).
IN_CHANNELS = 15
OUT_CHANNELS = 13

# Training drops samples whose clear target has more invalid pixels than this.
# Provisional ("mostly invalid"); confirm from the build_index summary.
MAX_INVALID_TARGET = 0.5

# s2cloudless settings, same as the official loader.
S2CLOUDLESS = dict(threshold=0.4, average_over=4, dilation_size=2, all_bands=True)

# Exact scene names, loaded from the single pinned split definition.
SPLITS = {name: set(scenes) for name, scenes in
          json.loads((Path(__file__).parent / "scripts/scenes.json").read_text())["splits"].items()}
