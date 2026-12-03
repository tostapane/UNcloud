"""Fetch a few SEN12MS-CR test images into demo/, without downloading the whole dataset.

    uv run python scripts/fetch_demo.py            # 10 images, about 27 GB read from the server

The TUM server only offers whole archives (8-49 GB each), but serves them over FTP, which allows
reading any part of a file. Each archive is fetched in 32 MB pieces over several connections at
once (one connection alone is slow and gets dropped), the pieces are fed to tar in order, and only
the chosen files are kept. tar stops once it has them all. The archives are sorted by scene, so
only the three test scenes that come early in their archives are used: winter 108, spring 106 and
summer 119. At most about 1 GB of pieces is on disk at once.

Images are picked at random (fixed seed), evenly over the three scenes, from
results/run1/test/model_per_image.csv, skipping any with blank target pixels. Writes demo/index.csv
and the files under demo/ROIs*/ as in the dataset. Re-running skips files that are already there.

Dataset: Ebel et al., "Multisensor Data Fusion for Cloud Removal in Global and All-Season
Sentinel-2 Imagery", IEEE TGRS 2020. CC-BY; contains Copernicus Sentinel data.
"""

import argparse
import csv
import random
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

SERVER = "ftp://dataserv.ub.tum.de"
LOGIN = "m1554803:m1554803"  # public credentials published with the dataset
SCENES = ["ROIs2017_winter_s1/s1_108", "ROIs1158_spring_s1/s1_106", "ROIs1868_summer_s1/s1_119"]
MODALITIES = ["s1", "s2", "s2_cloudy"]
ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["id", "split", "s1", "s2", "s2_cloudy", "coverage", "psnr_reported"]
PIECE = 32 * 2**20  # bytes per request
AHEAD = 4  # pieces fetched ahead of tar, per connection (bounds disk use)


def paths(sample_id):
    """ROIs2017_winter_108_p316 -> archive member path of each modality."""
    season_name, scene, patch = sample_id.rsplit("_", 2)
    return {m: f"{season_name}_{m}/{m}_{scene}/{season_name}_{m}_{scene}_{patch}.tif" for m in MODALITIES}


def choose(per_image_csv, n, seed):
    with open(per_image_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["scene"] in SCENES and int(r["n_valid_px"]) == 256 * 256]
    rows.sort(key=lambda r: r["id"])
    rng, chosen = random.Random(seed), []
    for i, scene in enumerate(SCENES):  # spread evenly over the scenes
        k = n // len(SCENES) + (i < n % len(SCENES))
        chosen += rng.sample([r for r in rows if r["scene"] == scene], k)
    return sorted(chosen, key=lambda r: r["id"])


def size_of(url):
    head = subprocess.run(["curl", "-sSI", "--user", LOGIN, url], capture_output=True, text=True, check=True)
    return int(re.search(r"Content-Length: (\d+)", head.stdout).group(1))


class Fetcher:
    """Downloads pieces of one archive over several connections; feed() hands them to tar in order."""

    def __init__(self, url, size, tmp, connections):
        self.url, self.size, self.tmp, self.connections = url, size, tmp, connections
        self.count = (size + PIECE - 1) // PIECE
        self.next, self.fed = 0, 0
        self.done, self.lock, self.stop = set(), threading.Condition(), threading.Event()
        self.procs = set()
        self.received = 0

    def piece(self, i):
        return self.tmp / f"{i:06d}"

    def take(self):
        with self.lock:
            while not self.stop.is_set() and (self.next >= self.count
                                              or self.next >= self.fed + AHEAD * self.connections):
                if self.next >= self.count:
                    return None
                self.lock.wait(1)
            if self.stop.is_set():
                return None
            self.next += 1
            return self.next - 1

    def worker(self):
        while (i := self.take()) is not None:
            start, end = i * PIECE, min((i + 1) * PIECE, self.size) - 1
            path = self.piece(i)
            while not self.stop.is_set():
                proc = subprocess.Popen(["curl", "-sS", "--max-time", "600", "--user", LOGIN,
                                         "-r", f"{start}-{end}", "-o", str(path), self.url],
                                        stderr=subprocess.DEVNULL)
                with self.lock:
                    self.procs.add(proc)
                proc.wait()
                with self.lock:
                    self.procs.discard(proc)
                if proc.returncode == 0 and path.exists() and path.stat().st_size == end - start + 1:
                    with self.lock:
                        self.done.add(i)
                        self.received += end - start + 1
                        self.lock.notify_all()
                    break
                time.sleep(5)  # dropped or refused: retry this piece

    def feed(self, sink):
        """Write pieces 0, 1, 2... to sink as they arrive. Returns False if sink closed (tar finished)."""
        for i in range(self.count):
            with self.lock:
                while i not in self.done:
                    self.lock.wait(1)
            try:
                sink.write(self.piece(i).read_bytes())
            except BrokenPipeError:
                return False
            self.piece(i).unlink()
            with self.lock:
                self.fed = i + 1
                self.lock.notify_all()
        return True

    def close(self):
        self.stop.set()
        with self.lock:
            for p in self.procs:
                p.kill()
            self.lock.notify_all()


def stream(archive, members, out, connections=8):
    """Extract members from one archive on the server, reading only as far as needed."""
    url = f"{SERVER}/{archive}"
    tmp, staging = out / f".{archive}.pieces", out / ".extracting"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(staging, ignore_errors=True)
    tmp.mkdir()
    staging.mkdir()
    fetcher = Fetcher(url, size_of(url), tmp, connections)
    threads = [threading.Thread(target=fetcher.worker, daemon=True) for _ in range(connections)]
    for t in threads:
        t.start()
    progress = threading.Thread(target=report, args=(fetcher,), daemon=True)
    progress.start()
    tar = subprocess.Popen(["tar", "xz", "-C", str(staging), "--occurrence=1", *members], stdin=subprocess.PIPE)
    try:
        fetcher.feed(tar.stdin)
        try:
            tar.stdin.close()
        except BrokenPipeError:
            pass
        tar.wait()
    finally:
        fetcher.close()
        if tar.poll() is None:
            tar.kill()
            tar.wait()
        shutil.rmtree(tmp, ignore_errors=True)
    if tar.returncode != 0:
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError(f"tar failed on {archive} (exit {tar.returncode})")
    for m in members:  # move only complete files, so a crash never leaves half a file behind
        (out / m).parent.mkdir(parents=True, exist_ok=True)
        (staging / m).replace(out / m)
    shutil.rmtree(staging, ignore_errors=True)


def report(fetcher, every=60):
    last, t0 = 0, time.time()
    while not fetcher.stop.is_set():
        time.sleep(every)
        with fetcher.lock:
            got = fetcher.received
        print(f"   {got / 1e9:.1f} GB read, {(got - last) / every / 1e6:.1f} MB/s, "
              f"{(time.time() - t0) / 60:.0f} min", flush=True)
        last = got


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "demo")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--connections", type=int, default=8)
    parser.add_argument("--per-image", type=Path, default=ROOT / "results/run1/test/model_per_image.csv")
    args = parser.parse_args()

    rows = choose(args.per_image, args.n, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(id=r["id"], split="test", **paths(r["id"]), coverage=r["coverage"],
                                 psnr_reported=r["psnr"]))
    print("chose:", ", ".join(r["id"] for r in rows), flush=True)

    # One pass per archive, in the order the archives are cheapest to reach
    for scene in SCENES:
        season = scene.split("_s1/")[0]
        for m in MODALITIES:
            wanted = [paths(r["id"])[m] for r in rows if r["scene"] == scene]
            missing = [p for p in wanted if not (args.out / p).exists()]
            if not missing:
                continue
            print(f"== {season}_{m}.tar.gz: {len(missing)} files", flush=True)
            stream(f"{season}_{m}.tar.gz", missing, args.out, args.connections)
    print(f"done: {len(rows)} images in {args.out}", flush=True)


if __name__ == "__main__":
    main()
