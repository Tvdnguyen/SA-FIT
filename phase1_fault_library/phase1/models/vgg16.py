"""vgg16 — VGG-16 with batch normalization on CIFAR-10 (BN folded into the convolutions).

``cifar10_vgg16_bn`` of github.com/chenyaofo/pytorch-cifar-models, the CIFAR
VGG-16 of the SFI literature (SAFFIRA, DDECS 2024): thirteen 3x3 convolutions
with padding 1 in five stages of 64, 128, 256, 512 and 512 channels, each stage
closed by a 2x2 max pooling, then 512 -> 512 -> 512 -> 10 dense layers:

    [L00, L01]  Conv2d 3->64, 64->64        32x32, K=27, 576
    [L02, L03]  Conv2d 64->128, 128->128    16x16, K=576, 1152
    [L04-L06]   Conv2d 128->256, 256->256x2 8x8,   K=1152, 2304, 2304
    [L07-L09]   Conv2d 256->512, 512->512x2 4x4,   K=2304, 4608, 4608
    [L10-L12]   Conv2d 512->512 x3          2x2,   K=4608
    [L13-L15]   Linear 512->512, 512->512, 512->10 (final logits)

Sixteen Conv/Linear layers. The trained weights live in the Phase-2 checkpoint;
the library only needs the shapes, so the weights here are random integers.
"""

from __future__ import annotations

import torch.nn as nn

from ..op_helpers import Requantize
from ._utils import init_int_weights

STAGES = [(3, 64, 64), (64, 128, 128), (128, 256, 256, 256), (256, 512, 512, 512), (512, 512, 512, 512)]

# One shift per Requantize (13 convolutions, 2 dense layers): the smallest that keeps the
# 99.9th percentile of the Gate 8 stimulus at or below 127 at every layer, in order
# (tools_local/seuline/int_shifts.py). A shift of 7 in the last two stages lets the stimulus
# of L12 and the first dense layer die out to zeros.
SHIFTS = [4, 5, 5, 6, 5, 6, 5, 6, 6, 6, 6, 6, 6, 5, 5]


def vgg16(seed: int = 0) -> nn.Sequential:
    layers: list[nn.Module] = []
    shifts = iter(SHIFTS)
    for stage in STAGES:
        for cin, cout in zip(stage[:-1], stage[1:]):
            layers += [nn.Conv2d(cin, cout, kernel_size=3, stride=1, padding=1, bias=True), nn.ReLU(),
                       Requantize(shift=next(shifts))]
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    layers.append(nn.Flatten())
    layers += [nn.Linear(512, 512, bias=True), nn.ReLU(), Requantize(shift=next(shifts)),
               nn.Linear(512, 512, bias=True), nn.ReLU(), Requantize(shift=next(shifts)),
               nn.Linear(512, 10, bias=True)]
    model = nn.Sequential(*layers)
    init_int_weights(model, w_range=2, b_range=50, seed=seed)
    return model
