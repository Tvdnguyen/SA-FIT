"""The INT8 chain of the judge is exact: batch layout cannot change a logit, and the cached suffix equals the chain.

Each test names the wrong implementation it catches.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from phase2.seuline.rtlsfi import Chain, Int8Judge


def _net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(2, 6, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(6, 8, 3), nn.ReLU(),
                         nn.Flatten(), nn.Linear(8 * 2 * 2, 5)).double().float().eval()


def _calib():
    return {"layers": {"0": {"A": 2.0, "W": 0.5}, "1": {"A": 1.5, "W": 0.4}, "2": {"A": 1.2, "W": 0.6}}}


def test_logits_do_not_depend_on_the_batch():
    # Wrong: GEMMs on scaled float operands, whose last-ulp noise depends on the batch and breaks exact
    # logit ties differently image by image.
    net = _net()
    X = torch.randn(64, 2, 8, 8)
    ch = Chain(net, _calib(), 0, X)
    full = ch.logits(X)
    for i in range(0, 64, 7):
        assert torch.equal(ch.logits(X[i:i + 1])[0], full[i])
    step = ch.sa[2] * ch.sw[2]
    assert torch.equal(full, torch.round(full / step) * step), "the last GEMM's logits are not integer * (sa * sw)"


@pytest.mark.parametrize("target", [0, 1, 2])
def test_cached_suffix_equals_the_chain(target):
    # Wrong: the suffix rescaling operands the chain does not rescale, or a requantizer applied to the
    # last GEMM.
    net = _net()
    X = torch.randn(16, 2, 8, 8)
    ch = Chain(net, _calib(), target, X)
    J = Int8Judge(ch, X, None, batch=1000)
    rng = np.random.default_rng(target)
    cells_n = J.zraw[0].numel()
    for i in range(16):
        cells = rng.choice(cells_n, size=3, replace=False)
        J.add(i, i, cells, rng.integers(-5000, 5000, 3).astype(np.float64))
    J.flush()
    assert J.checked and len(J.out) == 16
