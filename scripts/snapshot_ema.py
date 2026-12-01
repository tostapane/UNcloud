"""Save the EMA weights of every finished epoch while train.py runs, without touching it.

train.py rewrites latest.pt right after each validation (next_sample == 0) and every 30 min mid-epoch.
This polls latest.pt and, when it holds a finished epoch not yet saved, writes <out>/epoch_<N>.pt
in the same format as best.pt, so evaluate.py --checkpoint accepts it.

Usage (on the pod, in tmux): uv run python scripts/snapshot_ema.py /workspace/run1
"""

import sys
import time
from pathlib import Path

import torch


def snapshot(run, out):
    state = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
    if state["next_sample"] != 0:  # mid-epoch save, wait for the end of the epoch
        return
    path = out / f"epoch_{state['epoch']:03d}.pt"
    if path.exists():
        return
    weights = {k.removeprefix("module."): v for k, v in state["ema"].items() if k.startswith("module.")}
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=weights, model_args=state["model_args"], step=state["step"]), tmp)
    tmp.rename(path)
    print(f"saved {path}", flush=True)


def main(run, every=300):
    run = Path(run)
    out = run / "snapshots"
    out.mkdir(exist_ok=True)
    while True:
        try:
            snapshot(run, out)
        except (FileNotFoundError, EOFError, RuntimeError) as e:  # file being replaced, retry next poll
            print(f"retry: {e}", flush=True)
        time.sleep(every)


if __name__ == "__main__":
    main(sys.argv[1])
