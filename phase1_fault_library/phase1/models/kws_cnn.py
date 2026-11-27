"""kws_cnn — the small standard-convolution keyword-spotting CNN of Hello Edge.

The "CNN-S" of Zhang et al., Hello Edge: Keyword Spotting on Microcontrollers
(2017), github.com/ARM-software/ML-KWS-for-MCU (``create_cnn_model``,
``--model_size_info 28 10 4 1 1 30 10 4 2 1 16 128``), on the 49x10 MFCC of one
second of Speech Commands audio, with valid (zero) padding:

    [00] Conv2d(1, 28, k=(10, 4), stride=1)        49x10 -> 40x7,  K=40
    [03] Conv2d(28, 30, k=(10, 4), stride=(2, 1))  40x7 -> 16x4,   K=1120
    [07] Linear(30*16*4=1920, 16)                  (linear bottleneck, no activation)
    [09] Linear(16, 128)
    [12] Linear(128, 12)                           (final logits, 12 classes)

Five Conv/Linear layers. The trained weights live in the Phase-2 checkpoint; the
library only needs the shapes, so the weights here are random integers.
"""

from __future__ import annotations

import torch.nn as nn

from ..op_helpers import Requantize
from ._utils import init_int_weights


def kws_cnn(seed: int = 0) -> nn.Sequential:
    # Shifts keep the random stimulus near 20 to 40 per cell: K = 40 (shift 4),
    # K = 1120 and 1920 (shift 6), K = 16 (shift 2). The bottleneck output keeps
    # its sign (no ReLU), as in the float network.
    model = nn.Sequential(
        nn.Conv2d(1, 28, kernel_size=(10, 4), stride=1, padding=0, bias=True),
        nn.ReLU(),
        Requantize(shift=4),
        nn.Conv2d(28, 30, kernel_size=(10, 4), stride=(2, 1), padding=0, bias=True),
        nn.ReLU(),
        Requantize(shift=6),
        nn.Flatten(),
        nn.Linear(30 * 16 * 4, 16, bias=True),
        Requantize(shift=6),
        nn.Linear(16, 128, bias=True),
        nn.ReLU(),
        Requantize(shift=2),
        nn.Linear(128, 12, bias=True),
    )
    init_int_weights(model, w_range=2, b_range=50, seed=seed)
    return model
