"""Fully-connected (Linear) layer via tiled WS GEMM.

PyTorch convention: `nn.Linear` computes
    output[n, c_out] = sum_{c_in} input[n, c_in] * weight[c_out, c_in] + bias[c_out]

WS-mapping (parallel to conv2d.py): keep the DNN weight preloaded inside the
PEs, stream the activations through. In `ws_matmul(A, B) = A @ B`:
  - A = input         shape (N, in_features)         "input stream"
  - B = weight^T      shape (in_features, out_features) "preloaded weight"
  - result = A @ B    shape (N, out_features)         = input @ weight^T

Bias is added in Python after the SA pass.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataflows import WS
from .dataflows.base import DataflowPlugin
from .gemm import matmul


def linear_via_sa(
    input_t: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    pe_rows: int,
    pe_cols: int,
    work_dir: Path,
    dataflow: DataflowPlugin = WS,
    vcd_dir: Path | None = None,
) -> np.ndarray:
    """Run an FC layer on a systolic array, return INT32 (N, out_features)."""
    if input_t.dtype != np.int8:
        raise TypeError(f"input must be int8, got {input_t.dtype}")
    if weight.dtype != np.int8:
        raise TypeError(f"weight must be int8, got {weight.dtype}")
    if input_t.ndim != 2:
        raise ValueError(f"input must be 2-D (N, in_features), got {input_t.shape}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D (out_features, in_features), got {weight.shape}")

    N, in_features = input_t.shape
    out_features, in_features_w = weight.shape
    if in_features != in_features_w:
        raise ValueError(
            f"in_features mismatch: input {in_features}, weight {in_features_w}"
        )

    A = np.ascontiguousarray(input_t)              # (N, in_features)
    B = np.ascontiguousarray(weight.T)             # (in_features, out_features)

    result = matmul(
        A, B,
        dataflow=dataflow,
        pe_rows=pe_rows, pe_cols=pe_cols,
        work_dir=work_dir,
        vcd_dir=vcd_dir,
    )
    # result : (N, out_features), int32

    if bias is not None:
        if bias.dtype != np.int32:
            raise TypeError(f"bias must be int32, got {bias.dtype}")
        if bias.shape != (out_features,):
            raise ValueError(f"bias shape {bias.shape} != ({out_features},)")
        result = result + bias.reshape(1, out_features)

    return result.astype(np.int32, copy=False)
