"""predict.py on fake images with a tiny untrained model: outputs exist and scores are consistent."""

import csv

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

import predict
from model import UNet

P = 64
rng = np.random.default_rng(0)


def write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=P, height=P, count=len(arr), dtype=arr.dtype,
                       crs="EPSG:32737", transform=from_origin(0, 8e6, 10, 10)) as f:
        f.write(arr)


def fake_demo(root, n=2):
    rows = []
    for i in range(n):
        row = dict(id=f"ROIs2017_winter_108_p{i}", split="test", coverage="0.5",
                   s1=f"s1/{i}.tif", s2=f"s2/{i}.tif", s2_cloudy=f"s2_cloudy/{i}.tif")
        write(root / row["s1"], rng.uniform(-30, 1, (2, P, P)).astype(np.float32))
        write(root / row["s2"], rng.integers(1, 3000, (13, P, P), dtype=np.uint16))
        write(root / row["s2_cloudy"], rng.integers(1, 12000, (13, P, P), dtype=np.uint16))
        rows.append(row)
    rows.append(dict(rows[0], id="val_image", split="val"))  # not a test image: skipped
    with open(root / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args = dict(widths=(4, 4, 8, 8, 8), encoder_blocks=(1, 1, 1, 1, 1), attention_heads=2)
    torch.save({"model": UNet(**args).state_dict(), "model_args": args}, root / "best.pt")


def test_predict_writes_outputs(tmp_path):
    root, out = tmp_path / "demo", tmp_path / "out"
    fake_demo(root)
    predict.main(["--root", str(root), "--checkpoint", str(root / "best.pt"), "--out", str(out), "--fast"])
    with open(out / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == ["ROIs2017_winter_108_p0", "ROIs2017_winter_108_p1", "mean"]
    mean = np.mean([float(r["ours_psnr"]) for r in rows[:2]])
    assert abs(float(rows[2]["ours_psnr"]) - mean) < 1e-3
    for r in rows[:2]:
        assert (out / f"{r['id']}.png").stat().st_size > 0
        with rasterio.open(out / f"{r['id']}.tif") as f:
            assert f.count == 13 and f.dtypes[0] == "uint16"


def test_random_subset_is_seeded(tmp_path):
    root = tmp_path / "demo"
    fake_demo(root, n=4)
    ids = []
    for out in ("a", "b"):
        predict.main(["--root", str(root), "--checkpoint", str(root / "best.pt"), "--out", str(tmp_path / out),
                      "--fast", "--n", "2", "--seed", "3"])
        with open(tmp_path / out / "summary.csv", newline="") as f:
            ids.append([r["id"] for r in csv.DictReader(f)])
    assert ids[0] == ids[1] and len(ids[0]) == 3
