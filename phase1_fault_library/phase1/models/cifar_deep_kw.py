"""cifar_deep_kw — the OVAL21 "deep" CIFAR-10 network of the VNN-COMP benchmarks.

Architecture (Conv/FC only; ``cifar_model_deep`` of the OVAL21 sources):

    [00] Conv2d(3, 8, k=4, stride=2, pad=1)     32x32 -> 16x16, K=48
    [03] Conv2d(8, 8, k=3, stride=1, pad=1)     16x16 -> 16x16, K=72
    [06] Conv2d(8, 8, k=3, stride=1, pad=1)     16x16 -> 16x16, K=72
    [09] Conv2d(8, 8, k=4, stride=2, pad=1)     16x16 -> 8x8,   K=128
    [13] Linear(8*8*8=512, 100)
    [16] Linear(100, 10)                        (final logits, 10 CIFAR-10 classes)

Six Conv/Linear layers. The trained weights live in the Phase-2 checkpoint; the
library only needs the shapes, so the weights here are random integers.
"""

from __future__ import annotations

import torch.nn as nn

from ..op_helpers import Requantize
from ._utils import init_int_weights


def cifar_deep_kw(seed: int = 0) -> nn.Sequential:
    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=5),
        # Smaller shifts than the wide net's: with four stacked convolutions a
        # shift of 6 or 7 drives the random stimulus to zero by the first Linear,
        # and a layer whose operands are all zero has no active cycle to profile.
        nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=3),
        nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=3),
        nn.Conv2d(8, 8, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=4),
        nn.Flatten(),
        nn.Linear(8 * 8 * 8, 100, bias=True),
        nn.ReLU(),
        Requantize(shift=5),
        nn.Linear(100, 10, bias=True),
    )
    init_int_weights(model, w_range=2, b_range=50, seed=seed)
    return model
