"""Conv2d via im2col + tiled WS GEMM.

DNN convention: input is (N, C_in, H_in, W_in), weight is (C_out, C_in, kH, kW),
bias is (C_out,) or None. Padding is symmetric: `(pad_h, pad_w)` zeros on each
side along H and W (no asymmetric padding in this phase).

WS-mapping rationale: keep the DNN weight tensor preloaded inside the PEs and
stream im2col activation patches through. So in the underlying `ws_matmul(A, B)`
call:
  - A = im2col.T     shape (N * H_out * W_out, C_in * kH * kW)   "input stream"
  - B = weight^T     shape (C_in * kH * kW, C_out)                "preloaded weight"
  - result = A @ B   shape (N * H_out * W_out, C_out)
which is (W @ X)^T in the proposal's `O = W X` formulation. The reshape back to
(N, C_out, H_out, W_out) is a transpose of the C_out axis.

Bias is added in Python AFTER the SA pass; the SA itself only does INT8 GEMM.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataflows import WS
from .dataflows.base import DataflowPlugin
from .gemm import matmul


def conv2d_output_shape(
    H_in: int,
    W_in: int,
    kH: int,
    kW: int,
    stride: int | tuple[int, int],
    padding: int | tuple[int, int],
) -> tuple[int, int]:
    sh, sw = stride if isinstance(stride, tuple) else (stride, stride)
    ph, pw = padding if isinstance(padding, tuple) else (padding, padding)
    H_out = (H_in + 2 * ph - kH) // sh + 1
    W_out = (W_in + 2 * pw - kW) // sw + 1
    return H_out, W_out


def im2col(
    input_t: np.ndarray,
    kH: int,
    kW: int,
    sh: int,
    sw: int,
    ph: int,
    pw: int,
) -> np.ndarray:
    """(N, C_in, H_in, W_in) INT8 -> (C_in*kH*kW, N*H_out*W_out) INT8.

    Row r = c_in*kH*kW + kh*kW + kw,
    Col c = n*H_out*W_out + h_out*W_out + w_out.
    """
    if input_t.dtype != np.int8:
        raise TypeError(f"input must be int8, got {input_t.dtype}")
    if input_t.ndim != 4:
        raise ValueError(f"input must be 4-D, got shape {input_t.shape}")
    N, C_in, H, W = input_t.shape
    H_out, W_out = conv2d_output_shape(H, W, kH, kW, (sh, sw), (ph, pw))
    if H_out <= 0 or W_out <= 0:
        raise ValueError(f"output dim non-positive: H_out={H_out}, W_out={W_out}")

    if ph > 0 or pw > 0:
        padded = np.zeros((N, C_in, H + 2 * ph, W + 2 * pw), dtype=np.int8)
        padded[:, :, ph : ph + H, pw : pw + W] = input_t
    else:
        padded = input_t

    cols = np.zeros((C_in, kH, kW, N, H_out, W_out), dtype=np.int8)
    for kh in range(kH):
        for kw in range(kW):
            patch = padded[:, :, kh : kh + sh * H_out : sh,
                                 kw : kw + sw * W_out : sw]
            # patch: (N, C_in, H_out, W_out) -> (C_in, N, H_out, W_out)
            cols[:, kh, kw, :, :, :] = patch.transpose(1, 0, 2, 3)

    return cols.reshape(C_in * kH * kW, N * H_out * W_out)


def conv2d_via_sa(
    input_t: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    stride: int | tuple[int, int],
    padding: int | tuple[int, int],
    pe_rows: int,
    pe_cols: int,
    work_dir: Path,
    dataflow: DataflowPlugin = WS,
    vcd_dir: Path | None = None,
) -> np.ndarray:
    """Run Conv2d on a systolic array, return INT32 (N, C_out, H_out, W_out)."""
    if input_t.dtype != np.int8:
        raise TypeError(f"input must be int8, got {input_t.dtype}")
    if weight.dtype != np.int8:
        raise TypeError(f"weight must be int8, got {weight.dtype}")
    if input_t.ndim != 4:
        raise ValueError(f"input must be 4-D, got {input_t.shape}")
    if weight.ndim != 4:
        raise ValueError(f"weight must be 4-D, got {weight.shape}")

    sh, sw = stride if isinstance(stride, tuple) else (stride, stride)
    ph, pw = padding if isinstance(padding, tuple) else (padding, padding)

    N, C_in, H_in, W_in = input_t.shape
    C_out, C_in_w, kH, kW = weight.shape
    if C_in != C_in_w:
        raise ValueError(f"C_in mismatch: input {C_in}, weight {C_in_w}")

    H_out, W_out = conv2d_output_shape(H_in, W_in, kH, kW, (sh, sw), (ph, pw))
    K = C_in * kH * kW

    cols = im2col(input_t, kH, kW, sh, sw, ph, pw)        # (K, N*H_out*W_out)
    weight_flat = weight.reshape(C_out, K)                # (C_out, K)

    A = np.ascontiguousarray(cols.T)                      # (N*H_out*W_out, K)
    B = np.ascontiguousarray(weight_flat.T)               # (K, C_out)

    result = matmul(
        A, B,
        dataflow=dataflow,
        pe_rows=pe_rows, pe_cols=pe_cols,
        work_dir=work_dir,
        vcd_dir=vcd_dir,
    )
    # result: (N*H_out*W_out, C_out)
    output = (
        result.reshape(N, H_out, W_out, C_out)
              .transpose(0, 3, 1, 2)
              .astype(np.int32, copy=True)
    )

    if bias is not None:
        if bias.dtype != np.int32:
            raise TypeError(f"bias must be int32, got {bias.dtype}")
        if bias.shape != (C_out,):
            raise ValueError(f"bias shape {bias.shape} != ({C_out},)")
        output = output + bias.reshape(1, C_out, 1, 1)

    return output
