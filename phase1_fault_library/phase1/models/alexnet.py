"""alexnet — the CIFAR-10 AlexNet of the SFI literature (bearpaw/pytorch-classification).

The CIFAR variant of Krizhevsky et al. with the local response normalization and
the dropout removed and one dense layer (``models/cifar/alexnet.py`` of
github.com/bearpaw/pytorch-classification, used by SAFFIRA, DDECS 2024, and
FORTALESA, 2025):

    [00] Conv2d(3, 64, k=11, stride=4, pad=5)    32x32 -> 8x8, K=363   (MaxPool 2 -> 4x4)
    [03] Conv2d(64, 192, k=5, pad=2)             4x4 -> 4x4,   K=1600  (MaxPool 2 -> 2x2)
    [06] Conv2d(192, 384, k=3, pad=1)            2x2 -> 2x2,   K=1728
    [08] Conv2d(384, 256, k=3, pad=1)            2x2 -> 2x2,   K=3456
    [10] Conv2d(256, 256, k=3, pad=1)            2x2 -> 2x2,   K=2304  (MaxPool 2 -> 1x1)
    [14] Linear(256, 10)                         (final logits)

Six Conv/Linear layers. The trained weights live in the Phase-2 checkpoint; the
library only needs the shapes, so the weights here are random integers.
"""

from __future__ import annotations

import torch.nn as nn

from ..op_helpers import Requantize
from ._utils import init_int_weights


def alexnet(seed: int = 0) -> nn.Sequential:
    # Shift 6 after every convolution keeps the random stimulus near 20 to 35 per
    # cell for reductions of 363 to 3456 terms with weights in [-2, 2]; a shift
    # of 5 saturates the first layer's outputs at 127.
    model = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=5, bias=True),
        nn.ReLU(),
        Requantize(shift=6),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(64, 192, kernel_size=5, stride=1, padding=2, bias=True),
        nn.ReLU(),
        Requantize(shift=6),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(192, 384, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=6),
        nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=6),
        nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=6),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Flatten(),
        nn.Linear(256, 10, bias=True),
    )
    init_int_weights(model, w_range=2, b_range=50, seed=seed)
    return model
