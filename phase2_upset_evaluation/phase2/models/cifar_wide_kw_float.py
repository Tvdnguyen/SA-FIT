"""Float twin of cifar_wide_kw, the OVAL21 "wide" CIFAR-10 network (VNN-COMP 2021).

Same Conv/FC topology as the Phase-1 INT model
(``phase1_fault_library/phase1/models/cifar_wide_kw.py``) without Requantize.
The module positions match the published ``nn.Sequential`` (0 Conv, 2 Conv,
5 Linear, 7 Linear), so its state dict loads unchanged.

Conv/Linear ordinals (``layer_idx``) and their pre-activation shapes:

    [00] Conv2d(3, 16, 4, stride 2, pad 1)    -> pre-act (16, 16, 16)  layer_idx 0
    [02] Conv2d(16, 32, 4, stride 2, pad 1)   -> pre-act (32, 8, 8)    layer_idx 1
    [05] Linear(2048, 100)                    -> pre-act (100,)        layer_idx 2
    [07] Linear(100, 10)                      -> pre-act (10,)         layer_idx 3 (final)

Inputs are normalized with mean (0.485, 0.456, 0.406) and std 0.225, the
transform the network was trained with (dataset ``cifar10_oval``).
"""

from __future__ import annotations

import torch.nn as nn

EXPECTED_SHAPES = {
    0: (16, 16, 16),
    1: (32, 8, 8),
    2: (100,),
    3: (10,),
}


def CifarWideKWFloat() -> nn.Sequential:
    """Build the float cifar_wide_kw twin (float32)."""
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 100, bias=True),
        nn.ReLU(),
        nn.Linear(100, 10, bias=True),
    )
    return model.float()
