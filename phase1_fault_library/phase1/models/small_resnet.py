"""SmallResNet — ResNet-8 style for CIFAR-10.

Architecture (Conv/FC only — pool / relu / requant / add are bookkeeping):

    Stem
        Conv(3, 16, k=3, pad=1)           32x32, K=27

    Block 1 (in=16, out=16, stride=1) — identity skip
        conv1  Conv(16, 16, k=3, pad=1, s=1)
        conv2  Conv(16, 16, k=3, pad=1, s=1)

    Block 2 (in=16, out=32, stride=2) — projection skip
        conv1     Conv(16, 32, k=3, pad=1, s=2)
        conv2     Conv(32, 32, k=3, pad=1, s=1)
        shortcut  Conv(16, 32, k=1, pad=0, s=2)

    Block 3 (in=32, out=64, stride=2) — projection skip
        conv1     Conv(32, 64, k=3, pad=1, s=2)
        conv2     Conv(64, 64, k=3, pad=1, s=1)
        shortcut  Conv(32, 64, k=1, pad=0, s=2)

    Head
        MaxPool(8)  →  Flatten  →  Linear(64, 10)

Total Conv/FC = 1 (stem) + 2 (block1) + 3 (block2) + 3 (block3) + 1 (FC) = **10 layers**.

Skip-connection design (per-block):
    out      = requant_2(conv2(requant_1(relu(conv1(x)))))
    identity = requant_sc(shortcut(x))    if projection
             = x                          if identity
    out      = requant_add( relu(out + identity) )

`Requantize` shifts are tuned so that every inter-layer tensor stays in INT8
range (-128..127). The skip-add always sits inside a `requant_add` to fold
the post-add range back into INT8.

The skip ADD itself is not GEMM and does not get a fault entry; only the 10
Conv/FC layers above are profiled by Algorithm 1.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..op_helpers import Requantize
from ._utils import init_int_weights


class BasicBlock(nn.Module):
    """ResNet basic block with INT-aware Requantize on every branch."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        shift_conv1: int = 6,
        shift_conv2: int = 6,
        shift_sc: int = 4,
        shift_add: int = 1,
    ):
        super().__init__()
        self.has_proj = (stride != 1) or (in_ch != out_ch)
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=True,
        )
        self.requant_1 = Requantize(shift=shift_conv1)
        self.conv2 = nn.Conv2d(
            out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True,
        )
        self.requant_2 = Requantize(shift=shift_conv2)
        if self.has_proj:
            self.shortcut = nn.Conv2d(
                in_ch, out_ch, kernel_size=1, stride=stride, padding=0, bias=True,
            )
            self.requant_sc = Requantize(shift=shift_sc)
        else:
            self.shortcut = None
        self.requant_add = Requantize(shift=shift_add)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = F.relu(out)
        out = self.requant_1(out)
        out = self.conv2(out)
        out = self.requant_2(out)
        if self.shortcut is not None:
            identity = self.shortcut(x)
            identity = self.requant_sc(identity)
        else:
            identity = x
        out = out + identity
        out = F.relu(out)
        out = self.requant_add(out)
        return out


class SmallResNet(nn.Module):
    """ResNet-8 for CIFAR-10 (32x32x3 → 10 classes), 10 Conv/FC layers."""

    def __init__(self, seed: int = 0):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=True)
        self.requant_stem = Requantize(shift=5)
        self.block1 = BasicBlock(16, 16, stride=1)
        self.block2 = BasicBlock(16, 32, stride=2)
        self.block3 = BasicBlock(32, 64, stride=2)
        # After block3 the spatial dim is 8x8; collapse to 1x1 with MaxPool.
        self.pool = nn.MaxPool2d(kernel_size=8, stride=8, padding=0)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64, 10, bias=True)

        init_int_weights(self, w_range=2, b_range=50, seed=seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        out = F.relu(out)
        out = self.requant_stem(out)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.pool(out)
        out = self.flatten(out)
        out = self.fc(out)
        return out


def small_resnet(seed: int = 0) -> SmallResNet:
    return SmallResNet(seed=seed)
