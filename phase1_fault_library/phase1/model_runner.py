"""Generic forward pass for a sequential CNN, dispatching Conv2d/Linear to
either the SA simulator or a PyTorch reference.

The walker supports these layer types (covers rule 04's model-agnostic scope
minus BatchNorm and AvgPool, which are explicitly out of scope for Gate 6):

    - nn.Conv2d, nn.Linear          : dispatched to backend (SA or PyTorch).
    - nn.ReLU                       : numpy max(x, 0) on INT32.
    - nn.MaxPool2d                  : numpy maxpool on INT32.
    - nn.Flatten                    : numpy reshape((N, -1)).
    - phase1.op_helpers.Requantize  : numpy arithmetic-shift + INT8 clamp.

Layer weights are read from the `nn.Module` (cast back to int8 / int32 -- the
sample-model builders write integer-valued floats into the parameters, so this
cast is exact).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv2d import conv2d_via_sa
from .dataflows import WS
from .dataflows.base import DataflowPlugin
from .linear import linear_via_sa
from .op_helpers import Requantize, maxpool2d_int, quantize_to_int8


def _params_of_conv(layer: nn.Conv2d) -> tuple[np.ndarray, np.ndarray | None, tuple, tuple]:
    """Return (weight_int8, bias_int32_or_None, stride, padding) from a Conv2d."""
    weight = layer.weight.detach().to(torch.int32).numpy()
    if np.any((weight < -128) | (weight > 127)):
        raise ValueError(
            f"Conv2d weight out of INT8 range: min={int(weight.min())}, max={int(weight.max())}"
        )
    weight_i8 = weight.astype(np.int8)
    if layer.bias is not None:
        bias_i32 = layer.bias.detach().to(torch.int32).numpy().astype(np.int32)
    else:
        bias_i32 = None
    stride = layer.stride if isinstance(layer.stride, tuple) else (layer.stride, layer.stride)
    padding = layer.padding if isinstance(layer.padding, tuple) else (layer.padding, layer.padding)
    return weight_i8, bias_i32, stride, padding


def _params_of_linear(layer: nn.Linear) -> tuple[np.ndarray, np.ndarray | None]:
    weight = layer.weight.detach().to(torch.int32).numpy()
    if np.any((weight < -128) | (weight > 127)):
        raise ValueError(
            f"Linear weight out of INT8 range: min={int(weight.min())}, max={int(weight.max())}"
        )
    weight_i8 = weight.astype(np.int8)
    if layer.bias is not None:
        bias_i32 = layer.bias.detach().to(torch.int32).numpy().astype(np.int32)
    else:
        bias_i32 = None
    return weight_i8, bias_i32


def _layer_name(idx: int, layer: nn.Module) -> str:
    return f"L{idx:02d}_{type(layer).__name__}"


def run_model_sa(
    model: nn.Sequential,
    x_int8: np.ndarray,
    pe_rows: int,
    pe_cols: int,
    work_dir: Path,
    dataflow: DataflowPlugin = WS,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Walk `model`, sending Conv2d/Linear through the SA simulator.

    Returns
    -------
    (pre_acts, final)
        pre_acts : dict mapping layer name -> pre-activation output (INT32).
        final    : final tensor after the last layer (INT32 or INT8 depending
                   on whether the last layer is Requantize / Conv / Linear).
    """
    if x_int8.dtype != np.int8:
        raise TypeError(f"x must be int8, got {x_int8.dtype}")
    work_dir.mkdir(parents=True, exist_ok=True)

    pre_acts: dict[str, np.ndarray] = {}
    x = x_int8
    for i, layer in enumerate(model):
        name = _layer_name(i, layer)
        if isinstance(layer, nn.Conv2d):
            if x.dtype != np.int8:
                raise RuntimeError(
                    f"{name}: input must be INT8, got {x.dtype}. "
                    f"Insert a Requantize before this Conv2d."
                )
            weight, bias, stride, padding = _params_of_conv(layer)
            sub_dir = work_dir / name
            x = conv2d_via_sa(
                x, weight, bias, stride, padding,
                pe_rows=pe_rows, pe_cols=pe_cols, work_dir=sub_dir,
                dataflow=dataflow,
            )
            pre_acts[name] = x.copy()
        elif isinstance(layer, nn.Linear):
            if x.dtype != np.int8:
                raise RuntimeError(
                    f"{name}: input must be INT8, got {x.dtype}. "
                    f"Insert a Requantize before this Linear."
                )
            weight, bias = _params_of_linear(layer)
            sub_dir = work_dir / name
            x = linear_via_sa(
                x, weight, bias,
                pe_rows=pe_rows, pe_cols=pe_cols, work_dir=sub_dir,
                dataflow=dataflow,
            )
            pre_acts[name] = x.copy()
        elif isinstance(layer, nn.ReLU):
            x = np.maximum(x, 0)
        elif isinstance(layer, nn.MaxPool2d):
            x = maxpool2d_int(x, layer.kernel_size, layer.stride, layer.padding)
        elif isinstance(layer, Requantize):
            x = quantize_to_int8(x, layer.shift)
        elif isinstance(layer, nn.Flatten):
            x = x.reshape(x.shape[0], -1)
        else:
            raise NotImplementedError(f"{name}: unsupported layer {type(layer).__name__}")
    return pre_acts, x


def run_model_pytorch(
    model: nn.Sequential,
    x_int8: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Walk `model` using PyTorch F.conv2d / F.linear on float32. Cast results
    back to INT32 so they line up with the SA path's pre-activations.
    """
    if x_int8.dtype != np.int8:
        raise TypeError(f"x must be int8, got {x_int8.dtype}")

    pre_acts: dict[str, np.ndarray] = {}
    # We carry a float tensor whose values are exact integers throughout the
    # forward pass. Casting to int32 at the end of each Conv/Linear is exact
    # for our small models because the accumulator stays in float32 mantissa.
    x_t = torch.from_numpy(x_int8.astype(np.float32))

    for i, layer in enumerate(model):
        name = _layer_name(i, layer)
        if isinstance(layer, nn.Conv2d):
            weight, bias, stride, padding = _params_of_conv(layer)
            w = torch.from_numpy(weight.astype(np.float32))
            b = torch.from_numpy(bias.astype(np.float32)) if bias is not None else None
            x_t = F.conv2d(x_t, w, bias=b, stride=stride, padding=padding)
            pre_acts[name] = x_t.to(torch.int32).numpy()
        elif isinstance(layer, nn.Linear):
            weight, bias = _params_of_linear(layer)
            w = torch.from_numpy(weight.astype(np.float32))
            b = torch.from_numpy(bias.astype(np.float32)) if bias is not None else None
            x_t = F.linear(x_t, w, b)
            pre_acts[name] = x_t.to(torch.int32).numpy()
        elif isinstance(layer, nn.ReLU):
            x_t = F.relu(x_t)
        elif isinstance(layer, nn.MaxPool2d):
            x_t = F.max_pool2d(
                x_t,
                kernel_size=layer.kernel_size,
                stride=layer.stride,
                padding=layer.padding,
            )
        elif isinstance(layer, Requantize):
            x_t = layer(x_t)
        elif isinstance(layer, nn.Flatten):
            x_t = torch.flatten(x_t, start_dim=1)
        else:
            raise NotImplementedError(f"{name}: unsupported layer {type(layer).__name__}")

    final = x_t.to(torch.int32).numpy()
    return pre_acts, final
