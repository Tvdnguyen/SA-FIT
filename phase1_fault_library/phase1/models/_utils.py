"""Shared helpers for production model definitions."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def set_int_params(
    layer: nn.Module,
    w_range: int,
    b_range: int,
    rng: np.random.Generator,
) -> None:
    """Fill a Conv2d / Linear with random integer-valued weights and bias.

    Weights are guaranteed non-zero (legacy pitfall 2): a zero weight masks
    a multiplier bug at SA-verification time and later masks an injected
    fault at Algorithm 2 time.
    """
    w_shape = tuple(layer.weight.shape)
    w_vals = rng.integers(low=-w_range, high=w_range + 1, size=w_shape, dtype=np.int32)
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


def init_int_weights(model: nn.Module, w_range: int, b_range: int, seed: int) -> None:
    """Walk the model and INT-initialize every Conv2d / Linear."""
    rng = np.random.default_rng(seed)
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            set_int_params(m, w_range=w_range, b_range=b_range, rng=rng)
