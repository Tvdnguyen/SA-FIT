"""Float twin of VGG-16-BN on CIFAR-10 (``phase1_fault_library/phase1/models/vgg16.py``).

``cifar10_vgg16_bn`` of github.com/chenyaofo/pytorch-cifar-models with every
batch normalization folded into its convolution and the dropout of the
classifier left out (identity at inference): a flat Sequential of thirteen
3x3 convolutions (ReLU after each, a 2x2 max pooling after each stage), Flatten
and three dense layers. Inputs carry the normalization of dataset
``cifar10_colt`` (mean 0.4914/0.4822/0.4465, std 0.2023/0.1994/0.2010), the
one these weights were trained with.

Conv/Linear ordinals 0-12 are the convolutions (pre-activation 64x32x32 ...
512x2x2), 13-15 the dense layers (512, 512, 10).
"""
from __future__ import annotations

import torch.nn as nn

STAGES = [(3, 64, 64), (64, 128, 128), (128, 256, 256, 256), (256, 512, 512, 512), (512, 512, 512, 512)]

EXPECTED_SHAPES = {}
_i, _hw = 0, 32
for _s in STAGES:
    for _c in _s[1:]:
        EXPECTED_SHAPES[_i] = (_c, _hw, _hw)
        _i += 1
    _hw //= 2
EXPECTED_SHAPES.update({13: (512,), 14: (512,), 15: (10,)})


def VGG16Float(num_classes: int = 10) -> nn.Sequential:
    """Build the flat float VGG-16 twin (standard init, float32)."""
    layers: list[nn.Module] = []
    for stage in STAGES:
        for cin, cout in zip(stage[:-1], stage[1:]):
            layers += [nn.Conv2d(cin, cout, kernel_size=3, stride=1, padding=1, bias=True), nn.ReLU()]
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    layers += [nn.Flatten(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
               nn.Linear(512, num_classes)]
    return nn.Sequential(*layers).float()
