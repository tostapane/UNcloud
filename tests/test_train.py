from types import SimpleNamespace

import pytest
import torch

import train


def test_two_losses_use_different_valid_pixels():
    cloudy = torch.zeros(1, 13, 1, 2)
    cloudy[:, :, :, 1] = 1
    batch = {"clear": torch.zeros_like(cloudy), "valid": torch.tensor([[[[True, False]]]]),
             "cloud_prob": torch.tensor([[[[1.0, 0.25]]]])}
    reconstruction = torch.ones_like(cloudy, requires_grad=True)
    logits = torch.zeros_like(batch["cloud_prob"], requires_grad=True)
    l1, bce = train.losses(reconstruction, logits, cloudy, batch)
    assert l1.item() == 1
    assert bce.item() == pytest.approx(0.693147)
    (l1 + 0.01 * bce).backward()
    assert reconstruction.grad[0, 0, 0].tolist() == pytest.approx([1 / 13, 0])
    assert logits.grad.flatten().tolist() == pytest.approx([0, 0.0025])
    batch["valid"].fill_(False)
    empty = train.losses(reconstruction, logits, cloudy.zero_(), batch)
    assert [loss.item() for loss in empty] == [0, 0]


def test_resume_from_timed_checkpoint(tmp_path, monkeypatch):
    # Each training batch takes 901 simulated seconds. Fail after the first timed save
    clock = 0
    seen = []

    class Samples:
        def __len__(self):
            return 3

        def __getitem__(self, i):
            nonlocal clock
            if len(seen) == 2 and not args.resume:
                raise RuntimeError("interrupted")
            seen.append(i)
            clock += 901
            return sample

    class Heads(torch.nn.Conv2d):
        def forward(self, x):
            return super().forward(x).split((13, 1), dim=1)

    sample = dict(cloudy=torch.ones(13, 2, 2), radar=torch.zeros(2, 2, 2),
                  clear=torch.zeros(13, 2, 2), valid=torch.ones(1, 2, 2, dtype=torch.bool),
                  cloud_prob=torch.ones(1, 2, 2))
    monkeypatch.setattr(train, "SEN12MSCR", lambda index, root, split, **kw: Samples() if split == "train" else [sample])
    monkeypatch.setattr(train, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = Heads(15, 14, 1)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    args = SimpleNamespace(index=tmp_path / "index.csv", root=tmp_path, out=tmp_path,
                           hours=1, batch_size=1, workers=0, resume=False)
    args.index.write_text("fake index")
    with pytest.raises(RuntimeError, match="interrupted"):
        train.train(model, args)
    partial = torch.load(tmp_path / "latest.pt")
    assert (partial["epoch"], partial["next_sample"], partial["step"]) == (0, 2, 2)
    log = tmp_path / "log.csv"
    # A crash can leave complete rows and a partially written row ahead of latest.pt
    train.log_row(log, kind="train", epoch=0, step=3, l1="discarded")
    train.log_row(log, kind="val", epoch=0, step=3, val_psnr="discarded")
    with log.open("ab") as f:
        f.write(b"train,0,4")

    args.resume = True
    train.train(Heads(15, 14, 1), args)
    assert sorted(seen[:3]) == [0, 1, 2]
    assert len(seen) == 4
    latest = torch.load(tmp_path / "latest.pt")
    assert (latest["epoch"], latest["next_sample"], latest["step"]) == (2, 0, 4)
    assert latest["elapsed_seconds"] == 3604
    assert latest["ema"]["n_averaged"].item() == 4
    assert latest["optimizer"]["state"][0]["step"].item() == 4
    assert latest["model_args"] == {}
    best = torch.load(tmp_path / "best.pt")
    assert best["step"] in (3, 4) and best["model_args"] == {}
    rows = log.read_text().splitlines()
    assert rows[0].startswith("kind,epoch,step") and sum(r.startswith("val,") for r in rows) == 2
    assert len(rows) == 4 and "discarded" not in log.read_text()
    model.load_state_dict(best["model"])
    train.train(model, args)
    assert len(seen) == 4  # Resuming a completed run does no extra training


def test_failed_checkpoint_write_preserves_previous_weights(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    train.atomic_save({"step": 10}, path)

    def disk_full(state, file):
        file.write(b"incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", disk_full)
    with pytest.raises(OSError, match="disk full"):
        train.atomic_save({"step": 20}, path)
    assert torch.load(path) == {"step": 10}
