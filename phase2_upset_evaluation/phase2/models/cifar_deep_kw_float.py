"""Float twin of cifar_deep_kw, the OVAL21 "deep" CIFAR-10 network (VNN-COMP 2021).

Same Conv/FC topology as the Phase-1 INT model
(``phase1_fault_library/phase1/models/cifar_deep_kw.py``) without Requantize.
The module positions match the published ``nn.Sequential`` (0, 2, 4, 6 Conv,
9 Linear, 11 Linear), so its state dict loads unchanged.

Conv/Linear ordinals (``layer_idx``) and their pre-activation shapes:

    [00] Conv2d(3, 8, 4, stride 2, pad 1)     -> pre-act (8, 16, 16)   layer_idx 0
    [02] Conv2d(8, 8, 3, stride 1, pad 1)     -> pre-act (8, 16, 16)   layer_idx 1
    [04] Conv2d(8, 8, 3, stride 1, pad 1)     -> pre-act (8, 16, 16)   layer_idx 2
    [06] Conv2d(8, 8, 4, stride 2, pad 1)     -> pre-act (8, 8, 8)     layer_idx 3
    [09] Linear(512, 100)                     -> pre-act (100,)        layer_idx 4
    [11] Linear(100, 10)                      -> pre-act (10,)         layer_idx 5 (final)

Inputs are normalized with mean (0.485, 0.456, 0.406) and std 0.225, the
transform the network was trained with (dataset ``cifar10_oval``).
"""

from __future__ import annotations

import torch.nn as nn

EXPECTED_SHAPES = {
    0: (8, 16, 16),
    1: (8, 16, 16),
    2: (8, 16, 16),
    3: (8, 8, 8),
    4: (100,),
    5: (10,),
}


def CifarDeepKWFloat() -> nn.Sequential:
    """Build the float cifar_deep_kw twin (float32)."""
    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.Conv2d(8, 8, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(8 * 8 * 8, 100, bias=True),
        nn.ReLU(),
        nn.Linear(100, 10, bias=True),
    )
    return model.float()
