"""Non-GEMM operators used by the multi-layer forward pass.

For Phase 1 the only GEMM-style ops (Conv2d, Linear) go through the SA. The
remaining ops -- ReLU, MaxPool2d, Flatten, plus an explicit Requantize step
between successive Conv/Linear layers -- run in pure numpy on INT32 arrays.

`Requantize` is a custom `nn.Module` that lives inside the model. Both the
PyTorch path and the SA path call into `quantize_to_int8` with the same shift,
so the inter-layer INT8 tensors stay bit-identical across the two backends.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def quantize_to_int8(x: np.ndarray, shift: int) -> np.ndarray:
    """Arithmetic right-shift by `shift` bits, then clamp to signed INT8.

    `>>` on numpy signed integers is an arithmetic right shift (rounds toward
    -inf). PyTorch's `torch.floor_divide(x, 1<<shift)` follows the same rule,
    so the two paths produce identical INT8 tensors at every requantize point.
    """
    if shift < 0:
        raise ValueError(f"shift must be >= 0, got {shift}")
    if shift > 0:
        x = x.astype(np.int64) >> shift
    return np.clip(x, -128, 127).astype(np.int8)


def maxpool2d_int(
    x: np.ndarray,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int],
    padding: int | tuple[int, int],
) -> np.ndarray:
    """MaxPool2d for an integer-typed tensor. Matches `nn.MaxPool2d` semantics
    (padding fills with `-inf`; we use the dtype's minimum value to mimic that
    without introducing values larger than any real input)."""
    if x.ndim != 4:
        raise ValueError(f"expected 4-D (N, C, H, W), got {x.shape}")
    if not np.issubdtype(x.dtype, np.integer):
        raise TypeError(f"expected integer dtype, got {x.dtype}")

    kH, kW = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding

    N, C, H, W = x.shape
    H_out = (H + 2 * ph - kH) // sh + 1
    W_out = (W + 2 * pw - kW) // sw + 1
    if H_out <= 0 or W_out <= 0:
        raise ValueError(f"non-positive output: {H_out}x{W_out}")

    if ph > 0 or pw > 0:
        pad_val = np.iinfo(x.dtype).min
        padded = np.full((N, C, H + 2 * ph, W + 2 * pw), pad_val, dtype=x.dtype)
        padded[:, :, ph : ph + H, pw : pw + W] = x
    else:
        padded = x

    out = np.empty((N, C, H_out, W_out), dtype=x.dtype)
    for h in range(H_out):
        for w in range(W_out):
            patch = padded[:, :, h * sh : h * sh + kH, w * sw : w * sw + kW]
            out[:, :, h, w] = patch.reshape(N, C, -1).max(axis=2)
    return out


class Requantize(nn.Module):
    """Right-shift by `shift` bits then clamp to INT8 range.

    In the PyTorch path the input is a float tensor whose values are exact
    integers (sums of INT8 products that fit in float32 mantissa). The
    `torch.floor_divide` matches numpy's arithmetic `>>` semantics on negatives
    (rounds toward -inf), so the requantized tensor is bit-exact across paths.
    """

    def __init__(self, shift: int):
        super().__init__()
        if shift < 0:
            raise ValueError(f"shift must be >= 0, got {shift}")
        self.shift = int(shift)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.shift > 0:
            x = torch.floor_divide(x, 1 << self.shift)
        x = torch.clamp(x, -128, 127)
        return x

    def extra_repr(self) -> str:
        return f"shift={self.shift}"
