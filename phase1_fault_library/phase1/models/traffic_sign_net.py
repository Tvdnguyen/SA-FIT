"""TrafficSignNet — compact CNN for GTSRB (German Traffic Sign Recognition).

Architecture (Conv/FC only):

    [00] Conv2d(3, 16, k=3, pad=1)      32x32 -> 32x32, K=27
    [04] Conv2d(16, 32, k=3, pad=1)     16x16 -> 16x16, K=144
    [08] Conv2d(32, 64, k=3, pad=1)     8x8   -> 8x8,   K=288
    [13] Linear(64*4*4=1024, 128)
    [16] Linear(128, 43)                (final logits, 43 GTSRB classes)

Five Conv/Linear layers — matches proposal §4 preliminary experiment shape.
"""

from __future__ import annotations

import torch.nn as nn

from ..op_helpers import Requantize
from ._utils import init_int_weights


def traffic_sign_net(seed: int = 0) -> nn.Sequential:
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        Requantize(shift=5),
        nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        Requantize(shift=6),
        nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        Requantize(shift=7),
        nn.Flatten(),
        nn.Linear(64 * 4 * 4, 128, bias=True),
        nn.ReLU(),
        Requantize(shift=6),
        nn.Linear(128, 43, bias=True),
    )
    init_int_weights(model, w_range=2, b_range=50, seed=seed)
    return model
