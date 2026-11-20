"""End-to-end test of build_index + SEN12MSCR on a small fake dataset with planted problems.

Run: uv run pytest
"""

import csv

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

import config
from build_index import build
from dataset import SEN12MSCR

P = config.PATCH
rng = np.random.default_rng(0)

# scene -> {patch: kind}. Kinds: ok, nan_radar, blank_target, holed_twin, no_cloudy
FAKE = {
    "ROIs1158_spring_s1/s1_1": {30: "ok", 31: "nan_radar", 33: "holed_twin", 34: "no_cloudy", 35: "blank_target"},
    "ROIs1158_spring_s1/s1_106": {30: "ok", 31: "blank_target"},  # test; name starts like s1_1
    "ROIs2017_winter_s1/s1_22": {7: "ok"},  # val
}


def write(path, arr, x0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=P, height=P, count=len(arr), dtype=arr.dtype,
                       crs="EPSG:32737", transform=from_origin(x0, 8e6, 10, 10)) as f:
        f.write(arr)


def make_fake(root):
    for scene, patches in FAKE.items():
        season, folder = scene.split("_s1/")
        n = folder.split("_")[1]
        for p, kind in patches.items():
            x0 = 1280.0 * p
            radar = rng.uniform(-30, 1, (2, P, P)).astype(np.float32)
            cloudy = rng.integers(1, 13000, (13, P, P), dtype=np.uint16)
            clear = rng.integers(1, 9000, (13, P, P), dtype=np.uint16)
            if kind == "nan_radar":
                radar[:, :8] = np.nan
                radar[0, 8, 0] = np.inf
            if kind == "blank_target":
                clear[:] = 0
            if kind == "holed_twin":  # clear == cloudy, so augmentation must keep them equal
                cloudy[:, :64, :32] = 0
                clear = cloudy.copy()
            write(root / f"{scene}/{season}_s1_{n}_p{p}.tif", radar, x0)
            write(root / f"{season}_s2/s2_{n}/{season}_s2_{n}_p{p}.tif", clear, x0)
            if kind != "no_cloudy":
                write(root / f"{season}_s2_cloudy/s2_cloudy_{n}/{season}_s2_cloudy_{n}_p{p}.tif", cloudy, x0)
    for d in root.iterdir():
        (d / ".done").touch()  # as written by download.sh


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root, out = tmp_path_factory.mktemp("raw"), tmp_path_factory.mktemp("derived")
    make_fake(root)
    rows = build(root, out, workers=2, allow_partial=True)
    return root, out, {r["id"]: r for r in rows}


def test_index(data):
    root, out, rows = data
    assert set(rows) == {"ROIs1158_spring_1_p30", "ROIs1158_spring_1_p31", "ROIs1158_spring_1_p33",
                         "ROIs1158_spring_1_p35", "ROIs1158_spring_106_p30", "ROIs1158_spring_106_p31",
                         "ROIs2017_winter_22_p7"}  # p34 has no cloudy file
    assert rows["ROIs1158_spring_1_p30"]["split"] == "train"
    assert rows["ROIs1158_spring_106_p30"]["split"] == "test"  # exact match, not substring
    assert rows["ROIs2017_winter_22_p7"]["split"] == "val"
    assert float(rows["ROIs1158_spring_1_p31"]["invalid_s1"]) == pytest.approx((8 * P + 1) / P**2, abs=1e-6)  # NaN rows + one inf
    assert float(rows["ROIs1158_spring_1_p30"]["invalid_s1"]) == 0
    assert float(rows["ROIs1158_spring_1_p35"]["invalid_s2"]) == 1
    assert float(rows["ROIs1158_spring_1_p33"]["invalid_s2_cloudy"]) == pytest.approx(64 * 32 / P**2, abs=1e-6)
    for r in rows.values():
        assert 0 <= float(r["coverage"]) <= 1
        assert not r["s1"].startswith("/")  # relative paths
        with rasterio.open(out / r["mask"]) as f:
            assert (f.count, f.height, f.width, f.dtypes[0]) == (1, P, P, "uint8")


def test_refuses_bad_input(tmp_path):
    with pytest.raises(SystemExit, match="wrong --root"):
        build(tmp_path, tmp_path / "out", workers=1)
    make_fake(tmp_path / "raw")
    (tmp_path / "raw/ROIs2017_winter_s2_cloudy/.done").unlink()  # still extracting
    with pytest.raises(SystemExit, match="ROIs2017_winter_s2_cloudy"):
        build(tmp_path / "raw", tmp_path / "out", workers=1, allow_partial=True)


def test_resume(data):
    root, out, rows = data
    done = sorted((out / "index").glob("*.csv"))
    keep_mtime = done[1].stat().st_mtime_ns
    done[0].unlink()
    before = (out / "index.csv").read_text()
    build(root, out, workers=1, allow_partial=True)
    assert done[0].exists()
    assert done[1].stat().st_mtime_ns == keep_mtime  # finished scene not redone
    assert (out / "index.csv").read_text() == before


def test_dataset(data):
    root, out, _ = data
    index = out / "index.csv"
    train = SEN12MSCR(index, root, "train")
    test = SEN12MSCR(index, root, "test")
    assert {r["id"] for r in train.rows} == {"ROIs1158_spring_1_p30", "ROIs1158_spring_1_p31",
                                             "ROIs1158_spring_1_p33"}  # blank target dropped
    assert len(test) == 2  # test keeps the blank target
    assert len(SEN12MSCR(index, root, "val")) == 1

    shapes = {"cloudy": 13, "radar": 2, "clear": 13, "cloud_prob": 1, "valid": 1}
    for ds in (train, test):
        for i in range(len(ds)):
            s = ds[i]
            for name, c in shapes.items():
                assert s[name].shape == (c, P, P), name
            assert s["valid"].dtype == torch.bool
            for name in ("cloudy", "radar", "clear", "cloud_prob"):
                assert s[name].dtype == torch.float32
                assert torch.isfinite(s[name]).all() and s[name].min() >= 0 and s[name].max() <= 1, name

    nan = next(train[i] for i in range(len(train)) if train[i]["id"].endswith("p31"))
    assert (nan["radar"][:, :8] == 0).all() and nan["radar"][0, 8, 0] == 0  # NaN and +inf become 0

    blank = next(test[i] for i in range(2) if test[i]["id"].endswith("p31"))
    assert not blank["valid"].any()

    loader = torch.utils.data.DataLoader(train, batch_size=3)
    assert next(iter(loader))["cloudy"].shape == (3, 13, P, P)


def test_augmentation(data):
    root, out, _ = data
    ds = SEN12MSCR(out / "index.csv", root, "train", augment=True)
    i = next(i for i, r in enumerate(ds.rows) if r["id"].endswith("p33"))
    plain = SEN12MSCR(out / "index.csv", root, "train")[i]
    torch.manual_seed(0)
    changed = 0
    for _ in range(20):
        s = ds[i]
        assert torch.equal(s["cloudy"], s["clear"])  # same transform on both
        assert torch.equal(s["valid"][0], (s["clear"] != 0).any(0))  # validity moves with the target
        assert s["valid"].sum() == plain["valid"].sum()
        changed += not torch.equal(s["clear"], plain["clear"])
    assert changed > 0


def test_preflight(tmp_path, monkeypatch, capsys):
    import build_index as bi
    root, out = tmp_path / "raw", tmp_path / "out"
    make_fake(root)
    with pytest.raises(SystemExit, match="ROIs1868_summer"):  # full run needs every season
        bi.preflight(root, out)
    monkeypatch.setattr(config, "SEASONS", ["ROIs1158_spring", "ROIs2017_winter"])
    with pytest.raises(SystemExit, match="official lists"):  # and exactly the official scenes
        bi.preflight(root, out)
    monkeypatch.setattr(config, "SPLITS", {"train": {"ROIs1158_spring_s1/s1_1"},
                                          "val": {"ROIs2017_winter_s1/s1_22"},
                                          "test": {"ROIs1158_spring_s1/s1_106"}})
    scenes = bi.preflight(root, out)  # a missing partner is reported, not fatal
    assert len(scenes["ROIs1158_spring_s1/s1_1"]) == 4
    with open(out / "missing_triplets.csv") as f:
        assert list(csv.DictReader(f)) == [dict(id="ROIs1158_spring_1_p34", scene="ROIs1158_spring_s1/s1_1",
                                                missing_modalities="s2_cloudy")]
    bi.summary([])
    assert "WARNING: 0 test samples" in capsys.readouterr().out


def test_slice_creation_and_crs_validation(tmp_path):
    import build_index as bi
    from prepare_slice import prepare
    from check_slice import matched_files
    root, sliced = tmp_path / "raw", tmp_path / "slice"
    make_fake(root)
    with pytest.raises(ValueError, match="incomplete triplets"):
        matched_files(root)
    assert prepare(root, sliced, samples=4, scenes=3) == 4
    assert [len(paths) for paths in matched_files(sliced)] == [4, 4, 4]
    assert [len(items) for items in bi.inventory(sliced)[0].values()] == [2, 1, 1]
    # Keep selecting after the shortest scene is exhausted.
    uneven = tmp_path / "uneven-slice"
    assert prepare(root, uneven, samples=7, scenes=3) == 7
    assert [len(items) for items in bi.inventory(uneven)[0].values()] == [4, 2, 1]
    rows = build(sliced, tmp_path / "derived", workers=1, allow_partial=True)
    assert len(rows) == 4
    scene, items = next(iter(bi.inventory(sliced)[0].items()))
    with rasterio.open(sliced / items[0][3], "r+") as f:
        f.crs = "EPSG:32637"  # same transform, different hemisphere
    with pytest.raises(ValueError, match="CRS/transform"):
        matched_files(sliced)
    with pytest.raises(ValueError, match="CRS/transform"):
        bi.process_scene(sliced, tmp_path / "bad", scene, items)


def test_optical_only_orphans_and_empty_slice(tmp_path):
    from build_index import inventory
    from check_slice import matched_files
    with pytest.raises(ValueError, match="no complete triplets"):
        matched_files(tmp_path)
    write(tmp_path / "ROIs1158_spring_s2_cloudy/s2_cloudy_15/ROIs1158_spring_s2_cloudy_15_p100.tif",
          np.ones((13, P, P), dtype=np.uint16), 0)
    scenes, missing = inventory(tmp_path)
    assert missing[0]["missing_modalities"] == "s1;s2"
    with pytest.raises(ValueError, match="incomplete triplets"):
        matched_files(tmp_path)
