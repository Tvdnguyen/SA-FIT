"""Float twin of SmallResNet — the THIRD architecture, and the first with a
non-sequential (residual) topology.

Mirrors ``phase1_fault_library/phase1/models/small_resnet.py`` layer for layer
with every ``Requantize`` dropped and float32 parameters. The skip ``+`` is preserved: it is exactly what makes this model the
test case for the substitution split in :mod:`phase2.model_split` — a residual
branch crosses any cut placed inside a block, so an ``nn.Sequential`` slice
cannot express F1/F2 here.

**Layer ordinals.** Phase-1 assigned ``layer_idx`` in ``named_modules()``
registration order, so the constructor registration order below is load-bearing
and must not be reshuffled (``conv1``, ``conv2``, then ``shortcut`` inside a
block). The resulting map, matching
``runs/tmaps/small_resnet_*_PE16x16/_layers.log``:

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
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional cross-check consumed by the model-agnostic driver (same contract as
# the other float twins): pre-activation shape per layer_idx.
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


class BasicBlockFloat(nn.Module):
    """ResNet basic block, float32, Requantize stripped.

    Registration order (conv1, conv2, shortcut) IS the Phase-1 ``layer_idx``
    order — see the module docstring.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.has_proj = (stride != 1) or (in_ch != out_ch)
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=True,
        )
        self.conv2 = nn.Conv2d(
            out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True,
        )
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, padding=0,
                      bias=True)
            if self.has_proj else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        identity = self.shortcut(x) if self.shortcut is not None else x
        return F.relu(out + identity)


class SmallResNetFloatModule(nn.Module):
    """ResNet-8 for CIFAR-10 (3x32x32 -> 10 classes), 10 Conv/FC layers."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1,
                              bias=True)
        self.block1 = BasicBlockFloat(16, 16, stride=1)
        self.block2 = BasicBlockFloat(16, 32, stride=2)
        self.block3 = BasicBlockFloat(32, 64, stride=2)
        # After block3 the spatial dim is 8x8; collapse to 1x1 with MaxPool.
        self.pool = nn.MaxPool2d(kernel_size=8, stride=8, padding=0)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.stem(x))
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.flatten(self.pool(out))
        return self.fc(out)


def SmallResNetFloat() -> nn.Module:
    """Build the float SmallResNet twin (standard init, float32)."""
    return SmallResNetFloatModule().float()
