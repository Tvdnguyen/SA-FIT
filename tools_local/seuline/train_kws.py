#!/usr/bin/env python3
"""Train the Hello Edge keyword-spotting CNN-S on Speech Commands and write its float twin.

    python train_kws.py --data <data>/speech_commands_mfcc --out <ckpt dir>/KWSCNNFloat_speech_commands.pt \\
        --work <run dir>/train [--steps 10000,10000,10000] [--seed 0]

Recipe of github.com/ARM-software/ML-KWS-for-MCU (train.py, CNN): Adam, batch
100, 30,000 steps at learning rates 5e-4, 1e-4 and 2e-5 (10,000 each), dropout
0.5 after both convolutions and the 128-unit layer; every training clip is
shifted in time by up to 100 ms and, with probability 0.8, mixed with a random
second of background noise at a volume up to 0.1 (silence clips always get
noise, at a volume up to 1). The MFCC (``phase2.kws_features``) are computed on
the fly from the augmented waveforms. The checkpoint is the network at the step
of best validation accuracy, without the dropout layers (the twin); its
accuracy is measured on the dataset's 12-class test set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase2.kws_features import CLIP, MFCC
from phase2.models.kws_cnn_float import KWSCNNFloat

SOURCE = "https://github.com/ARM-software/ML-KWS-for-MCU (models.py create_cnn_model, train.py)"
MODULE = "phase2.models.kws_cnn_float:KWSCNNFloat"


def train_net() -> nn.Sequential:
    t = KWSCNNFloat()
    layers = list(t)
    # Dropout after both convolutions' ReLU and after the 128-unit ReLU, as in create_cnn_model.
    return nn.Sequential(layers[0], layers[1], nn.Dropout(0.5), layers[2], layers[3], nn.Dropout(0.5),
                         layers[4], layers[5], layers[6], layers[7], nn.Dropout(0.5), layers[8])


def to_twin(net: nn.Sequential) -> nn.Sequential:
    twin = KWSCNNFloat()
    src = [m for m in net if not isinstance(m, nn.Dropout)]
    for a, b in zip(twin, src):
        if type(a) is not type(b):
            raise AssertionError(f"layer {type(a).__name__} vs {type(b).__name__}")
        if hasattr(a, "weight"):
            a.load_state_dict(b.state_dict())
    return twin.eval()


def augment(wav, y, noise, rng, dev):
    """Time shift up to 100 ms, then background noise (always for silence, class 0)."""
    B = wav.shape[0]
    x = wav.to(dev).float() / 32768.0
    shift = torch.from_numpy(rng.integers(-1600, 1601, size=B)).to(dev)
    idx = torch.arange(CLIP, device=dev)[None, :] - shift[:, None]
    ok = (idx >= 0) & (idx < CLIP)
    x = torch.where(ok, x.gather(1, idx.clamp(0, CLIP - 1)), torch.zeros_like(x))
    seg = []
    for _ in range(B):
        n = noise[int(rng.integers(len(noise)))]
        s = int(rng.integers(0, n.numel() - CLIP + 1))
        seg.append(n[s:s + CLIP])
    seg = torch.stack(seg).to(dev)
    sil = (y.to(dev) == 0)
    vol = torch.from_numpy(rng.uniform(0, 0.1, size=B).astype(np.float32)).to(dev)
    vol = torch.where(torch.from_numpy(rng.random(B) < 0.8).to(dev), vol, torch.zeros_like(vol))
    vol = torch.where(sil, torch.from_numpy(rng.uniform(0, 1.0, size=B).astype(np.float32)).to(dev), vol)
    return torch.clamp(x + vol[:, None] * seg, -1.0, 1.0)


@torch.no_grad()
def accuracy(net, x, y, dev):
    net.eval()
    correct = 0
    for i in range(0, x.shape[0], 1000):
        correct += int((net(x[i:i + 1000].to(dev)).argmax(1).cpu() == y[i:i + 1000]).sum())
    return correct / x.shape[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the speech_commands_mfcc directory of kws_data.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--steps", default="10000,10000,10000")
    ap.add_argument("--lrs", default="5e-4,1e-4,2e-5")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = Path(a.data)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    tr = torch.load(d / "train_wav.pt")
    va, te = torch.load(d / "val.pt"), torch.load(d / "test.pt")
    noise = torch.load(d / "noise.pt")
    fe = MFCC().to(dev)
    net = train_net().to(dev)
    steps = [int(s) for s in a.steps.split(",")]
    lrs = [float(v) for v in a.lrs.split(",")]
    opt = torch.optim.Adam(net.parameters(), lr=lrs[0])
    n = tr["wav"].shape[0]
    log = open(work / "train_log.jsonl", "a")
    best, best_state, step, t0 = -1.0, None, 0, time.time()
    for stage, (ns, lr) in enumerate(zip(steps, lrs)):
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(ns):
            net.train()
            b = torch.from_numpy(rng.integers(0, n, size=a.batch))
            x = fe(augment(tr["wav"][b], tr["y"][b], noise, rng, dev))
            loss = F.cross_entropy(net(x), tr["y"][b].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 1000 == 0:
                acc = accuracy(net, va["x"], va["y"], dev)
                rec = {"step": step, "lr": lr, "loss": float(loss), "val_acc": acc, "seconds": round(time.time() - t0, 1)}
                if acc > best:
                    best, best_state = acc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    rec["best"] = True
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
    net.load_state_dict(best_state)
    twin = to_twin(net.cpu())
    acc_te = accuracy(twin, te["x"], te["y"], "cpu")
    acc_va = accuracy(twin, va["x"], va["y"], "cpu")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model_module": MODULE, "dataset": "speech_commands", "test_acc": acc_te, "test_images": int(te["y"].numel()),
            "val_acc": acc_va, "input_shape": [1, 49, 10], "num_classes": 12, "source": SOURCE,
            "recipe": {"steps": steps, "learning_rates": lrs, "batch": a.batch, "optimizer": "Adam",
                       "dropout": 0.5, "time_shift_ms": 100, "background_frequency": 0.8,
                       "background_volume": 0.1, "silence_unknown_percent": 10, "seed": a.seed,
                       "selection": "best validation accuracy, checked every 1,000 steps"}}
    torch.save({"state_dict": twin.state_dict(), **meta}, out)
    meta.update({"ckpt_path": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()})
    Path(str(out).replace(".pt", ".json")).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
