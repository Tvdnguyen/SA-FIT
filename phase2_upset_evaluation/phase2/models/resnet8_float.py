"""Float twin of resnet8, the image-classification network of MLPerf Tiny.

Mirrors ``phase1_fault_library/phase1/models/resnet8.py`` layer for layer with
every ``Requantize`` dropped, batch normalization folded into the convolutions
(``tools_local/train_resnet8.py`` trains with it and folds it), and global
average pooling over the 8x8 map. The blocks are the SmallResNet blocks, so
the registration order, and with it the ``layer_idx`` of every Conv/Linear, is
the one documented in ``small_resnet_float.py``:

    L00 stem              pre-act (16, 32, 32)
    L01 block1.conv1      pre-act (16, 32, 32)
    L02 block1.conv2      pre-act (16, 32, 32)
    L03 block2.conv1      pre-act (32, 16, 16)
    L04 block2.conv2      pre-act (32, 16, 16)
    L05 block2.shortcut   pre-act (32, 16, 16)
    L06 block3.conv1      pre-act (64,  8,  8)
    L07 block3.conv2      pre-act (64,  8,  8)
    L08 block3.shortcut   pre-act (64,  8,  8)
    L09 fc                pre-act (10,)              final

Inputs use the CIFAR-10 normalization of dataset ``cifar10``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .small_resnet_float import BasicBlockFloat

EXPECTED_SHAPES = {
    0: (16, 32, 32),
    1: (16, 32, 32),
    2: (16, 32, 32),
    3: (32, 16, 16),
    4: (32, 16, 16),
    5: (32, 16, 16),
    6: (64, 8, 8),
    7: (64, 8, 8),
    8: (64, 8, 8),
    9: (10,),
}


class ResNet8FloatModule(nn.Module):
    """MLPerf Tiny ResNet-8 for CIFAR-10, batch normalization folded."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=True)
        self.block1 = BasicBlockFloat(16, 16, stride=1)
        self.block2 = BasicBlockFloat(16, 32, stride=2)
        self.block3 = BasicBlockFloat(32, 64, stride=2)
        self.pool = nn.AvgPool2d(kernel_size=8, stride=8, padding=0)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.stem(x))
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.flatten(self.pool(out))
        return self.fc(out)


def ResNet8Float() -> nn.Module:
    """Build the float resnet8 twin (float32)."""
    return ResNet8FloatModule().float()
