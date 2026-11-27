"""cifar_wide_kw — the OVAL21 "wide" CIFAR-10 network of the VNN-COMP benchmarks.

Architecture (Conv/FC only):

    [00] Conv2d(3, 16, k=4, stride=2, pad=1)    32x32 -> 16x16, K=48
    [03] Conv2d(16, 32, k=4, stride=2, pad=1)   16x16 -> 8x8,   K=256
    [07] Linear(32*8*8=2048, 100)
    [10] Linear(100, 10)                        (final logits, 10 CIFAR-10 classes)

Four Conv/Linear layers. The trained weights live in the Phase-2 checkpoint; the
library only needs the shapes, so the weights here are random integers.
"""

from __future__ import annotations

import torch.nn as nn

from ..op_helpers import Requantize
from ._utils import init_int_weights


def cifar_wide_kw(seed: int = 0) -> nn.Sequential:
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=5),
        nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=7),
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 100, bias=True),
        nn.ReLU(),
        Requantize(shift=7),
        nn.Linear(100, 10, bias=True),
    )
    init_int_weights(model, w_range=2, b_range=50, seed=seed)
    return model
