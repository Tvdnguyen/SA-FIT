"""Float twin of the CIFAR-10 AlexNet (``phase1_fault_library/phase1/models/alexnet.py``).

The CIFAR variant of bearpaw/pytorch-classification (``models/cifar/alexnet.py``):
no local response normalization, no dropout, one dense layer. Same Conv/FC
topology as the Phase-1 INT model, Requantize stripped, float32 parameters.

Conv/Linear ordinals (``layer_idx``) and their pre-activation shapes:
    [00] Conv2d(3, 64, 11, stride=4, pad=5)   -> pre-act (64, 8, 8)    layer_idx 0
    [03] Conv2d(64, 192, 5, pad=2)            -> pre-act (192, 4, 4)   layer_idx 1
    [06] Conv2d(192, 384, 3, pad=1)           -> pre-act (384, 2, 2)   layer_idx 2
    [08] Conv2d(384, 256, 3, pad=1)           -> pre-act (256, 2, 2)   layer_idx 3
    [10] Conv2d(256, 256, 3, pad=1)           -> pre-act (256, 2, 2)   layer_idx 4
    [14] Linear(256, 10)                      -> pre-act (10,)         layer_idx 5 (final)
"""
from __future__ import annotations

import torch.nn as nn

EXPECTED_SHAPES = {
    0: (64, 8, 8),
    1: (192, 4, 4),
    2: (384, 2, 2),
    3: (256, 2, 2),
    4: (256, 2, 2),
    5: (10,),
}


def AlexNetFloat(num_classes: int = 10) -> nn.Sequential:
    """Build the flat float AlexNet twin (standard init, float32)."""
    model = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=5, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(64, 192, kernel_size=5, stride=1, padding=2, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(192, 384, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Flatten(),
        nn.Linear(256, num_classes, bias=True),
    )
    return model.float()
