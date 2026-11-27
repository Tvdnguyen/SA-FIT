"""resnet8 — the image-classification reference network of the MLPerf Tiny benchmark.

Architecture of ``resnet_v1_eembc`` in mlcommons/tiny
(benchmark/training/image_classification/keras_model.py, release of 2021-12-13):
three residual stacks of 16, 32 and 64 filters, global average pooling, one
dense layer. Batch normalization is folded into the convolutions at
inference, so the array sees Conv2d with bias.

    Stem
        Conv(3, 16, k=3, pad=1)                     32x32, K=27
    Block 1 (16 -> 16, stride 1) — identity skip
        conv1  Conv(16, 16, k=3, pad=1, s=1)
        conv2  Conv(16, 16, k=3, pad=1, s=1)
    Block 2 (16 -> 32, stride 2) — projection skip
        conv1     Conv(16, 32, k=3, pad=1, s=2)
        conv2     Conv(32, 32, k=3, pad=1, s=1)
        shortcut  Conv(16, 32, k=1, pad=0, s=2)
    Block 3 (32 -> 64, stride 2) — projection skip
        conv1     Conv(32, 64, k=3, pad=1, s=2)
        conv2     Conv(64, 64, k=3, pad=1, s=1)
        shortcut  Conv(32, 64, k=1, pad=0, s=2)
    Head
        AvgPool(8)  ->  Flatten  ->  Linear(64, 10)

Ten Conv/FC layers, in the registration order of the SmallResNet blocks. The
average over the 8x8 map is a sum and a right shift by 6 in integer arithmetic.
The trained weights live in the Phase-2 checkpoint; the library only needs the
shapes, so the weights here are random integers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..op_helpers import Requantize
from ._utils import init_int_weights
from .small_resnet import BasicBlock


class IntAvgPool(nn.Module):
    """Average over the whole spatial map as a sum and a right shift (floor)."""

    def __init__(self, shift: int):
        super().__init__()
        self.shift = int(shift)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.sum(dim=(2, 3), keepdim=True)
        return torch.floor_divide(s, 1 << self.shift)


class ResNet8(nn.Module):
    """MLPerf Tiny ResNet-8 for CIFAR-10 (32x32x3 -> 10 classes), 10 Conv/FC layers."""

    def __init__(self, seed: int = 0):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=True)
        self.requant_stem = Requantize(shift=5)
        self.block1 = BasicBlock(16, 16, stride=1)
        self.block2 = BasicBlock(16, 32, stride=2)
        self.block3 = BasicBlock(32, 64, stride=2)
        self.pool = IntAvgPool(shift=6)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64, 10, bias=True)
        init_int_weights(self, w_range=2, b_range=50, seed=seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.stem(x))
        out = self.requant_stem(out)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.flatten(self.pool(out))
        return self.fc(out)


def resnet8(seed: int = 0) -> ResNet8:
    return ResNet8(seed=seed)
