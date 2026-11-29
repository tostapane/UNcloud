"""Download the UnCRtainTS metric code at the pinned revision, for the comparison in tests/test_evaluate.py.

Usage: uv run python scripts/fetch_upstream_metrics.py        # into .cache/uncrtaints (gitignored)

The files are not vendored: the UnCRtainTS repository has no license file at this revision.
evaluate.py reimplements the metric definitions; this copy is only used to check them.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import UPSTREAM_REVISION  # noqa: E402

FILES = {
    "model/src/learning/metrics.py": "7cdb95d8e4da14c0884d159a8f0416b3eefc216e9ff18662cac67ab0109eb82b",
    "util/pytorch_ssim/__init__.py": "513715aa8ab5acab935586930d2bbae38c10d6bfefdf74a6a2f6cc81b07152d4",
}
DEFAULT_DEST = Path(__file__).resolve().parents[1] / ".cache" / "uncrtaints"


def fetch(dest=DEFAULT_DEST):
    base = f"https://raw.githubusercontent.com/PatrickTUM/UnCRtainTS/{UPSTREAM_REVISION}"
    for name, digest in FILES.items():
        with urllib.request.urlopen(f"{base}/{name}", timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name} does not match the pinned sha256")
        path = Path(dest) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(f"UnCRtainTS {UPSTREAM_REVISION[:8]} metric code in {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    fetch(ap.parse_args().dest)
