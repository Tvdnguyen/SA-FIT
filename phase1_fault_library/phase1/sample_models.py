"""Two small CNN architectures with INT8-valued weights baked in.

The weights are drawn from a narrow integer range so that per-layer
accumulators stay within INT32 and (after each Requantize) re-fit into INT8.
The `shift` values were tuned empirically per layer to keep the inter-layer
INT8 tensors meaningfully non-saturated.

Built as `nn.Sequential` of standard PyTorch layers + our `Requantize`. The
sample models are intentionally small enough that the SA simulation runs in a
few seconds per forward pass; Phase 1 is validating the framework, not
training a model.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .op_helpers import Requantize


def _set_int_params(layer: nn.Module, w_range: int, b_range: int, rng: np.random.Generator):
    """Fill a Conv2d / Linear with random integer-valued weights and biases."""
    w_shape = tuple(layer.weight.shape)
    w_vals = rng.integers(low=-w_range, high=w_range + 1, size=w_shape, dtype=np.int32)
    # Avoid zero weights (legacy pitfall 2).
    while np.any(w_vals == 0):
        mask = w_vals == 0
        w_vals = np.where(
            mask,
            rng.integers(low=-w_range, high=w_range + 1, size=w_shape, dtype=np.int32),
            w_vals,
        )
    layer.weight.data = torch.from_numpy(w_vals.astype(np.float32))
    if layer.bias is not None:
        b_shape = tuple(layer.bias.shape)
        b_vals = rng.integers(low=-b_range, high=b_range + 1, size=b_shape, dtype=np.int32)
        layer.bias.data = torch.from_numpy(b_vals.astype(np.float32))


def lenet_like(seed: int = 0) -> nn.Sequential:
    """LeNet-5-shaped CNN for an (1, 1, 8, 8) input.

    Architecture (5 Conv/Linear layers):
        Conv2d(1, 4, k=3, pad=1)    -> (N, 4, 8, 8)
        ReLU
        MaxPool2d(2)                -> (N, 4, 4, 4)
        Requantize(shift=3)
        Conv2d(4, 8, k=3, pad=1)    -> (N, 8, 4, 4)
        ReLU
        MaxPool2d(2)                -> (N, 8, 2, 2)
        Requantize(shift=5)
        Flatten                     -> (N, 32)
        Linear(32, 16)              -> (N, 16)
        ReLU
        Requantize(shift=4)
        Linear(16, 10)              -> (N, 10)  (final logits, INT32)
    """
    rng = np.random.default_rng(seed)
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        Requantize(shift=3),
        nn.Conv2d(4, 8, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        Requantize(shift=5),
        nn.Flatten(),
        nn.Linear(32, 16, bias=True),
        nn.ReLU(),
        Requantize(shift=4),
        nn.Linear(16, 10, bias=True),
    )
    for layer in model:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            _set_int_params(layer, w_range=4, b_range=50, rng=rng)
    return model


def small_cifar(seed: int = 0) -> nn.Sequential:
    """Slightly larger CNN for an (1, 3, 12, 12) input.

    Architecture (4 Conv/Linear layers):
        Conv2d(3, 8, k=3, pad=1)    -> (N, 8, 12, 12)
        ReLU
        MaxPool2d(2)                -> (N, 8, 6, 6)
        Requantize(shift=4)
        Conv2d(8, 16, k=3, pad=1)   -> (N, 16, 6, 6)
        ReLU
        MaxPool2d(2)                -> (N, 16, 3, 3)
        Requantize(shift=5)
        Flatten                     -> (N, 144)
        Linear(144, 32)             -> (N, 32)
        ReLU
        Requantize(shift=5)
        Linear(32, 10)              -> (N, 10)
    """
    rng = np.random.default_rng(seed)
    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        Requantize(shift=4),
        nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        Requantize(shift=5),
        nn.Flatten(),
        nn.Linear(144, 32, bias=True),
        nn.ReLU(),
        Requantize(shift=5),
        nn.Linear(32, 10, bias=True),
    )
    for layer in model:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            _set_int_params(layer, w_range=3, b_range=50, rng=rng)
    return model
