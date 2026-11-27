#!/usr/bin/env python3
"""Import the pretrained CIFAR-10 VGG-16-BN of chenyaofo/pytorch-cifar-models as a folded float twin.

    python import_vgg16.py --weights cifar10_vgg16_bn-*.pt --url <release url> --data <root> \\
        --out <ckpt dir>/VGG16Float_cifar10.pt

The release checkpoint is the state dict of that repository's ``vgg16_bn``:
``features`` = (Conv2d 3x3 pad 1 with bias, BatchNorm2d, ReLU) per layer and a
2x2 max pooling after each of the five stages; ``classifier`` = Linear 512->512,
ReLU, Dropout, Linear 512->512, ReLU, Dropout, Linear 512->10. The network is
rebuilt here, the state dict loaded, each batch normalization folded into its
convolution (eps 1e-5), and the result loaded into ``phase2.models.vgg16_float``.
The folded twin must give the logits of the original to 1e-3 on four test
batches; its accuracy is measured on the 10,000 test images under the
normalization these weights were trained with (dataset ``cifar10_colt``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

from phase2.dataset import DATASET_SPECS
from phase2.models.vgg16_float import STAGES, VGG16Float

MODULE = "phase2.models.vgg16_float:VGG16Float"


def original() -> nn.Module:
    feats: list[nn.Module] = []
    for stage in STAGES:
        for cin, cout in zip(stage[:-1], stage[1:]):
            feats += [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        feats.append(nn.MaxPool2d(2, 2))

    class VGG(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(*feats)
            self.classifier = nn.Sequential(nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(),
                                            nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(),
                                            nn.Linear(512, 10))

        def forward(self, x):
            return self.classifier(torch.flatten(self.features(x), 1))

    return VGG()


@torch.no_grad()
def fold(net: nn.Module) -> nn.Sequential:
    twin = VGG16Float()
    convs = [m for m in twin if isinstance(m, nn.Conv2d)]
    lins = [m for m in twin if isinstance(m, nn.Linear)]
    f = list(net.features)
    pairs = [(f[i], f[i + 1]) for i in range(len(f)) if isinstance(f[i], nn.Conv2d)]
    if len(pairs) != len(convs):
        raise AssertionError(f"{len(pairs)} convolutions in the original, {len(convs)} in the twin")
    for (c, bn), t in zip(pairs, convs):
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        t.weight.copy_(c.weight * s[:, None, None, None])
        t.bias.copy_((c.bias - bn.running_mean) * s + bn.bias)
    for src, t in zip([m for m in net.classifier if isinstance(m, nn.Linear)], lins):
        t.load_state_dict(src.state_dict())
    return twin.eval()


@torch.no_grad()
def evaluate(model, loader):
    correct = total = 0
    for x, y in loader:
        correct += int((model(x).argmax(1) == y).sum())
        total += int(y.numel())
    return correct / total, total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    net = original()
    sd = torch.load(a.weights, map_location="cpu")
    net.load_state_dict(sd.get("state_dict", sd) if isinstance(sd, dict) else sd)
    net.eval()
    twin = fold(net)
    spec = DATASET_SPECS["cifar10_colt"]
    te = torchvision.datasets.CIFAR10(a.data, train=False, download=False,
                                      transform=T.Compose([T.ToTensor(), T.Normalize(spec.mean, spec.std)]))
    tel = torch.utils.data.DataLoader(te, batch_size=500, shuffle=False, num_workers=2)
    gap = 0.0
    with torch.no_grad():
        for i, (x, _) in enumerate(tel):
            gap = max(gap, float((net(x) - twin(x)).abs().max()))
            if i == 3:
                break
    acc, total = evaluate(twin, tel)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model_module": MODULE, "dataset": "cifar10_colt", "test_acc": acc, "test_images": total,
            "bn_fold_max_logit_gap": gap, "normalize": True, "mean": spec.mean, "std": spec.std,
            "input_shape": [3, 32, 32], "num_classes": 10, "source": a.url,
            "source_sha256": hashlib.sha256(Path(a.weights).read_bytes()).hexdigest(),
            "recipe": "pretrained cifar10_vgg16_bn of chenyaofo/pytorch-cifar-models; batch normalization folded"}
    torch.save({"state_dict": twin.state_dict(), **meta}, out)
    meta.update({"ckpt_path": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()})
    Path(str(out).replace(".pt", ".json")).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return 0 if gap < 1e-3 else 3


if __name__ == "__main__":
    raise SystemExit(main())
