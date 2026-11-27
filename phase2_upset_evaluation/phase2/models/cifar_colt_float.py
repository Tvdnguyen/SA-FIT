"""Float twin of cifar_colt, the COLT CIFAR-10 network of the VNN-COMP cifar2020 benchmark.

Same Conv/FC topology as the Phase-1 INT model
(``phase1_fault_library/phase1/models/cifar_colt.py``) without Requantize.
The module order matches the node order of ``cifar10_2_255_simplified.onnx``
(Conv, Relu, Conv, Relu, Conv, Relu, Flatten, Gemm, Relu, Gemm).

Conv/Linear ordinals (``layer_idx``) and their pre-activation shapes:

    [00] Conv2d(3, 32, 3, stride 1, pad 1)     -> pre-act (32, 32, 32)  layer_idx 0
    [02] Conv2d(32, 32, 4, stride 2, pad 1)    -> pre-act (32, 16, 16)  layer_idx 1
    [04] Conv2d(32, 128, 4, stride 2, pad 1)   -> pre-act (128, 8, 8)   layer_idx 2
    [07] Linear(8192, 250)                     -> pre-act (250,)        layer_idx 3
    [09] Linear(250, 10)                       -> pre-act (10,)         layer_idx 4 (final)

Inputs are normalized with mean (0.4914, 0.4822, 0.4465) and std
(0.2023, 0.1994, 0.2010), the transform of the benchmark's specifications
(dataset ``cifar10_colt``).
"""

from __future__ import annotations

import torch.nn as nn

EXPECTED_SHAPES = {
    0: (32, 32, 32),
    1: (32, 16, 16),
    2: (128, 8, 8),
    3: (250,),
    4: (10,),
}


def CifarColtFloat() -> nn.Sequential:
    """Build the float cifar_colt twin (float32)."""
    model = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        nn.Conv2d(32, 128, kernel_size=4, stride=2, padding=1, bias=True),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(128 * 8 * 8, 250, bias=True),
        nn.ReLU(),
        nn.Linear(250, 10, bias=True),
    )
    return model.float()
