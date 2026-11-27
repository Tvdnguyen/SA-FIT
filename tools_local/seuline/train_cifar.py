#!/usr/bin/env python3
"""Train a CIFAR-10 network of the reliability literature and write its float twin.

    python train_cifar.py --arch alexnet --data <root> --out <ckpt dir>/AlexNetFloat_cifar10.pt \\
        --work <run dir>/train [--epochs 164] [--lr 0.1] [--seed 0]

``alexnet``: the CIFAR AlexNet of bearpaw/pytorch-classification (no local
response normalization, no dropout), trained with that repository's CIFAR
recipe: SGD with momentum 0.9 and weight decay 5e-4, batch 128, learning rate
0.1 divided by 10 at epochs 81 and 122 of 164, random crop with 4-pixel padding
and horizontal flip. The network has no batch normalization, so the trained
network is the twin itself. The inputs carry the CIFAR-10 normalization of
dataset ``cifar10``. If the loss stops being finite, training restarts from the
initial weights with the learning rate divided by 10 (the checkpoint records
the rate that finished).

The checkpoint holds the twin's state dict and the recipe; the json beside it
adds the file's sha256. Accuracy is measured on the 10,000 test images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

from phase2.dataset import DATASET_SPECS

ARCHS = {
    "alexnet": {"module": "phase2.models.alexnet_float:AlexNetFloat",
                "source": "https://github.com/bearpaw/pytorch-classification/blob/master/models/cifar/alexnet.py",
                "epochs": 164, "milestones": (81, 122), "lr": 0.1, "batch": 128, "wd": 5e-4},
}


def build(module: str):
    import importlib
    mod, fn = module.split(":")
    return getattr(importlib.import_module(mod), fn)()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        p = model(x.to(device)).argmax(1).cpu()
        correct += int((p == y).sum())
        total += int(y.numel())
    return correct / total, total


def train(spec, a, trl, tel, device, lr, log):
    torch.manual_seed(a.seed)
    model = build(spec["module"]).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=spec["wd"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, list(spec["milestones"]), gamma=0.1)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tot = n = 0.0
        for x, y in trl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = F.cross_entropy(model(x), y)
            if not math.isfinite(float(loss)):
                return None
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * y.numel()
            n += y.numel()
        sched.step()
        rec = {"epoch": ep + 1, "loss": tot / n, "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1)}
        if (ep + 1) % 10 == 0 or ep + 1 == a.epochs:
            rec["test_acc"] = evaluate(model, tel, device)[0]
            torch.save({"state_dict": model.state_dict(), "epoch": ep + 1}, Path(a.work) / f"{a.arch}_train.pt")
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(ARCHS))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    spec = ARCHS[a.arch]
    a.epochs = a.epochs or spec["epochs"]
    lr = a.lr or spec["lr"]
    np.random.seed(a.seed)
    Path(a.work).mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nw = int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    ds = DATASET_SPECS["cifar10"]
    norm = T.Normalize(ds.mean, ds.std)
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    test_tf = T.Compose([T.ToTensor(), norm])
    tr = torchvision.datasets.CIFAR10(a.data, train=True, download=False, transform=train_tf)
    te = torchvision.datasets.CIFAR10(a.data, train=False, download=False, transform=test_tf)
    trl = torch.utils.data.DataLoader(tr, batch_size=spec["batch"], shuffle=True, num_workers=nw,
                                      persistent_workers=True)
    tel = torch.utils.data.DataLoader(te, batch_size=500, shuffle=False, num_workers=nw)
    log = open(Path(a.work) / "train_log.jsonl", "a")
    restarts = []
    model = None
    for _ in range(3):
        model = train(spec, a, trl, tel, device, lr, log)
        if model is not None:
            break
        restarts.append(lr)
        lr /= 10.0
        print(json.dumps({"restart": True, "lr": lr}), flush=True)
    if model is None:
        raise SystemExit("the loss diverged at every learning rate tried")
    twin = model.cpu().eval()
    acc, total = evaluate(twin, tel, "cpu")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model_module": spec["module"], "dataset": "cifar10", "test_acc": acc, "test_images": total,
            "normalize": True, "mean": ds.mean, "std": ds.std, "input_shape": [3, 32, 32], "num_classes": 10,
            "source": spec["source"],
            "recipe": {"arch": a.arch, "epochs": a.epochs, "batch": spec["batch"],
                       "optimizer": f"SGD(lr {lr}, momentum 0.9, weight decay {spec['wd']})",
                       "milestones": list(spec["milestones"]), "gamma": 0.1, "diverged_at_lr": restarts,
                       "augmentation": "RandomCrop(32, padding 4) + horizontal flip",
                       "inputs": "cifar10 normalization", "seed": a.seed}}
    torch.save({"state_dict": twin.state_dict(), **meta}, out)
    meta.update({"ckpt_path": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()})
    Path(str(out).replace(".pt", ".json")).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
