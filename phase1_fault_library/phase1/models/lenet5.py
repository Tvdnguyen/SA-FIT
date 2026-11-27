"""LeNet-5 (modernized) for MNIST.

Architecture (Conv/FC only — pool/relu/requant/flatten are bookkeeping):

    [00] Conv2d(1, 6, k=5, pad=0)       28x28 -> 24x24,  K=25
    [04] Conv2d(6, 16, k=5, pad=0)      12x12 -> 8x8,    K=150
    [09] Linear(16*4*4=256, 120)
    [12] Linear(120, 84)
    [15] Linear(84, 10)                 (final logits)

Five Conv/Linear layers — exactly what Algorithm 1 will profile.

Differences from the 1998 LeNet-5:
  - ReLU instead of tanh.
  - MaxPool2d instead of AvgPool2d.
  - INT-valued weights + `Requantize` shifts kept activations in INT8 range.
"""

from __future__ import annotations

import torch.nn as nn

from ..op_helpers import Requantize
from ._utils import init_int_weights


def lenet5(seed: int = 0) -> nn.Sequential:
    model = nn.Sequential(
        nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        Requantize(shift=4),
        nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        Requantize(shift=6),
        nn.Flatten(),
        nn.Linear(16 * 4 * 4, 120, bias=True),
        nn.ReLU(),
        Requantize(shift=5),
        nn.Linear(120, 84, bias=True),
        nn.ReLU(),
        Requantize(shift=3),
        nn.Linear(84, 10, bias=True),
    )
    init_int_weights(model, w_range=2, b_range=50, seed=seed)
    return model
