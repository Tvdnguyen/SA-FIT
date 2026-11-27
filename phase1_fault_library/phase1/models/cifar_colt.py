"""cifar_colt — the COLT CIFAR-10 network of the VNN-COMP cifar2020 benchmark (2/255).

Architecture (Conv/FC only; ``cifar10_2_255_simplified.onnx`` of VNN-COMP 2021,
trained with COLT at l_inf 2/255, Balunovic and Vechev, ICLR 2020):

    [00] Conv2d(3, 32, k=3, stride=1, pad=1)     32x32 -> 32x32, K=27
    [03] Conv2d(32, 32, k=4, stride=2, pad=1)    32x32 -> 16x16, K=512
    [06] Conv2d(32, 128, k=4, stride=2, pad=1)   16x16 -> 8x8,   K=512
    [10] Linear(128*8*8=8192, 250)
    [13] Linear(250, 10)                         (final logits, 10 CIFAR-10 classes)

Five Conv/Linear layers. The trained weights live in the Phase-2 checkpoint; the
library only needs the shapes, so the weights here are random integers.
"""

from __future__ import annotations

import torch.nn as nn

from ..op_helpers import Requantize
from ._utils import init_int_weights


def cifar_colt(seed: int = 0) -> nn.Sequential:
    model = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=5),
        # Shift 5 after both K=512 convolutions keeps the random stimulus near
        # 10 to 15 per cell; a shift of 7 (the wide net's) leaves most operands
        # of the third convolution at zero.
        nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=5),
        nn.Conv2d(32, 128, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        Requantize(shift=5),
        nn.Flatten(),
        nn.Linear(128 * 8 * 8, 250, bias=True),
        nn.ReLU(),
        Requantize(shift=7),
        nn.Linear(250, 10, bias=True),
    )
    init_int_weights(model, w_range=2, b_range=50, seed=seed)
    return model
