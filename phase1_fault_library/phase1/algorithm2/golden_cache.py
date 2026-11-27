"""Build the (A, B) GEMM matrices + per-layer geometry for Algorithm 2.

A worker needs three pieces of layer-specific data:

  1. The flat GEMM operands `A (M, K)` and `B (K, N)` in INT8.
     For Conv2d: A = im2col(input).T, B = weight.reshape(C_out, K).T
     For Linear: A = input, B = weight.T
  2. Per-pass tile slices `A_sub, B_sub` (just slice of A/B for a given
     `(m_chunk_idx, k_tile, n_tile)`). Computed lazily by `tile_for_pass`.
  3. ConvParams (for inverse col2im) or batch / out_features (for Linear).

`LayerData.from_model_layer(...)` re-runs the deterministic PyTorch
forward (with the same seed used to build the model) so a worker only
needs the model name + layer index + dataflow + PE size to reconstruct
everything — no need to ship gigabytes of cached activations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from ..conv2d import im2col, conv2d_output_shape
from ..fault_mapping.inverse_col2im import ConvParams
from ..models import INPUT_SHAPE
from ..models import (cifar_base_kw, cifar_colt, cifar_deep_kw, cifar_wide_kw, lenet5, resnet8,
                      traffic_sign_net, small_resnet, alexnet, kws_cnn, vgg16)


_MODEL_FACTORIES = {
    "lenet5":          lenet5,
    "traffic_sign_net": traffic_sign_net,
    "small_resnet":    small_resnet,
    "cifar_wide_kw":   cifar_wide_kw,
    "cifar_base_kw":   cifar_base_kw,
    "cifar_deep_kw":   cifar_deep_kw,
    "cifar_colt":      cifar_colt,
    "resnet8":         resnet8,
    "alexnet":         alexnet,
    "kws_cnn":         kws_cnn,
    "vgg16":           vgg16,
}


def _build_model(model_name: str, seed: int = 0) -> nn.Module:
    if model_name not in _MODEL_FACTORIES:
        raise ValueError(f"unknown model {model_name!r}")
    return _MODEL_FACTORIES[model_name](seed=seed)


def _capture_layer_input(
    model: nn.Module,
    layer_idx: int,
    input_shape: tuple,
    input_seed: int = 0,
) -> tuple[nn.Module, str, np.ndarray]:
    """Run a deterministic dummy forward and capture the INT8 input to the
    `layer_idx`-th Conv/Linear (in forward order)."""
    targets = [
        (name, m) for name, m in model.named_modules()
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]
    captured: dict[str, torch.Tensor] = {}
    order: list[str] = []
    handles = []

    def hook_for(name):
        def _h(_mod, inputs):
            if name not in captured:
                captured[name] = inputs[0].detach().clone()
                order.append(name)
        return _h

    for name, m in targets:
        handles.append(m.register_forward_pre_hook(hook_for(name)))

    try:
        model.eval()
        # Deterministic input — same as Gate 8 profiling used.
        g = torch.Generator()
        g.manual_seed(input_seed)
        x = torch.randint(-128, 128, input_shape, generator=g, dtype=torch.int64)
        x = x.to(torch.float32)
        with torch.no_grad():
            model(x)
    finally:
        for h in handles:
            h.remove()

    if not (0 <= layer_idx < len(order)):
        raise IndexError(
            f"layer_idx={layer_idx} out of range [0, {len(order)}) for "
            f"{len(order)} Conv/Linear layers"
        )
    target_name = order[layer_idx]
    target_module = dict(targets)[target_name]
    x_in = captured[target_name].detach().cpu().numpy()
    x_in = np.round(x_in)
    if (x_in < -128).any() or (x_in > 127).any():
        raise ValueError(
            f"layer input range [{x_in.min()}, {x_in.max()}] outside INT8"
        )
    return target_module, target_name, x_in.astype(np.int8)


@dataclass
class LayerData:
    """Everything Algorithm 2 needs for one layer."""
    model_name: str
    layer_idx: int
    layer_name: str
    layer_type: str         # "Conv2d" / "Linear"
    A: np.ndarray            # int8, shape (M, K)
    B: np.ndarray            # int8, shape (K, N)
    M: int
    K: int
    N: int
    # Conv-only:
    conv_params: Optional[ConvParams] = None
    # Linear-only:
    n_batch: int = 0
    out_features: int = 0

    # ---- tile slicing -------------------------------------------------------

    def tile_for_pass_ws(self, m_chunk_idx: int, k_tile: int, n_tile: int,
                         pe_rows: int, pe_cols: int,
                         m_chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Replicate `dataflows/ws.py` tile slicing."""
        import math
        K_pad = math.ceil(self.K / pe_rows) * pe_rows
        N_pad = math.ceil(self.N / pe_cols) * pe_cols
        A_padded = _pad_int8(self.A, (self.M, K_pad))
        B_padded = _pad_int8(self.B, (K_pad, N_pad))

        m_start = m_chunk_idx * m_chunk_size
        m_end = min(m_start + m_chunk_size, self.M)
        A_m_chunk = np.zeros((m_chunk_size, K_pad), dtype=np.int8)
        A_m_chunk[: m_end - m_start] = A_padded[m_start:m_end]
        A_sub = A_m_chunk[:, k_tile * pe_rows : (k_tile + 1) * pe_rows]
        B_sub = B_padded[
            k_tile * pe_rows : (k_tile + 1) * pe_rows,
            n_tile * pe_cols : (n_tile + 1) * pe_cols,
        ]
        return A_sub, B_sub

    def tile_for_pass_is(self, m_tile: int, k_tile: int, n_chunk_idx: int,
                         pe_rows: int, pe_cols: int,
                         n_chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Replicate `dataflows/input_stationary.py` tile slicing."""
        import math
        M_pad = math.ceil(self.M / pe_rows) * pe_rows
        K_pad = math.ceil(self.K / pe_cols) * pe_cols
        A_padded = _pad_int8(self.A, (M_pad, K_pad))
        B_padded = _pad_int8(self.B, (K_pad, self.N))

        n_start = n_chunk_idx * n_chunk_size
        n_end = min(n_start + n_chunk_size, self.N)
        B_n_chunk = np.zeros((K_pad, n_chunk_size), dtype=np.int8)
        B_n_chunk[:, : n_end - n_start] = B_padded[:, n_start:n_end]

        A_sub = A_padded[
            m_tile * pe_rows : (m_tile + 1) * pe_rows,
            k_tile * pe_cols : (k_tile + 1) * pe_cols,
        ]
        B_sub = B_n_chunk[k_tile * pe_cols : (k_tile + 1) * pe_cols, :]
        return A_sub, B_sub

    def tile_for_pass_os(self, m_tile: int, n_tile: int, k_chunk_idx: int,
                         pe_rows: int, pe_cols: int,
                         k_chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Replicate `dataflows/output_stationary.py` tile slicing."""
        import math
        M_pad = math.ceil(self.M / pe_rows) * pe_rows
        N_pad = math.ceil(self.N / pe_cols) * pe_cols
        A_padded = _pad_int8(self.A, (M_pad, self.K))
        B_padded = _pad_int8(self.B, (self.K, N_pad))

        k_start = k_chunk_idx * k_chunk_size
        k_end = min(k_start + k_chunk_size, self.K)
        k_real = k_end - k_start

        A_sub = np.zeros((pe_rows, k_chunk_size), dtype=np.int8)
        A_sub[:, :k_real] = A_padded[
            m_tile * pe_rows : (m_tile + 1) * pe_rows,
            k_start:k_end,
        ]
        B_sub = np.zeros((k_chunk_size, pe_cols), dtype=np.int8)
        B_sub[:k_real, :] = B_padded[
            k_start:k_end,
            n_tile * pe_cols : (n_tile + 1) * pe_cols,
        ]
        return A_sub, B_sub

    # ---- factory ------------------------------------------------------------

    @classmethod
    def from_model_layer(
        cls,
        model_name: str,
        layer_idx: int,
        *,
        model_seed: int = 0,
        input_seed: int = 0,
    ) -> "LayerData":
        """Rebuild A, B, ConvParams for one Conv/Linear layer of a model."""
        if model_name not in INPUT_SHAPE:
            raise ValueError(f"unknown model {model_name!r}")
        in_shape = INPUT_SHAPE[model_name]
        model = _build_model(model_name, seed=model_seed)
        layer, layer_name, x_int8 = _capture_layer_input(
            model, layer_idx, in_shape, input_seed=input_seed,
        )

        if isinstance(layer, nn.Conv2d):
            weight = layer.weight.detach().cpu().numpy().round().astype(np.int8)
            sh, sw = layer.stride if isinstance(layer.stride, tuple) else (layer.stride, layer.stride)
            ph, pw = layer.padding if isinstance(layer.padding, tuple) else (layer.padding, layer.padding)

            N, C_in, H_in, W_in = x_int8.shape
            C_out, C_in_w, kH, kW = weight.shape
            H_out, W_out = conv2d_output_shape(H_in, W_in, kH, kW, (sh, sw), (ph, pw))

            cols = im2col(x_int8, kH, kW, sh, sw, ph, pw)        # (K, N*H_out*W_out)
            weight_flat = weight.reshape(C_out, -1)              # (C_out, K)
            A = np.ascontiguousarray(cols.T)                     # (N*H_out*W_out, K)
            B = np.ascontiguousarray(weight_flat.T)              # (K, C_out)

            cp = ConvParams(
                N=N, C_in=C_in, C_out=C_out, H_in=H_in, W_in=W_in,
                kH=kH, kW=kW, stride_h=sh, stride_w=sw, pad_h=ph, pad_w=pw,
            )
            return cls(
                model_name=model_name,
                layer_idx=layer_idx,
                layer_name=layer_name,
                layer_type="Conv2d",
                A=A, B=B,
                M=A.shape[0], K=A.shape[1], N=B.shape[1],
                conv_params=cp,
            )

        elif isinstance(layer, nn.Linear):
            weight = layer.weight.detach().cpu().numpy().round().astype(np.int8)
            x = x_int8
            if x.ndim != 2:
                x = x.reshape(x.shape[0], -1)
            A = np.ascontiguousarray(x)                          # (N, in_features)
            B = np.ascontiguousarray(weight.T)                   # (in_features, out_features)
            return cls(
                model_name=model_name,
                layer_idx=layer_idx,
                layer_name=layer_name,
                layer_type="Linear",
                A=A, B=B,
                M=A.shape[0], K=A.shape[1], N=B.shape[1],
                n_batch=A.shape[0],
                out_features=B.shape[1],
            )

        raise TypeError(f"layer {layer_name} is {type(layer).__name__}, not Conv2d/Linear")


# ---- helpers --------------------------------------------------------------


def _pad_int8(M: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    if M.shape == target_shape:
        return M
    out = np.zeros(target_shape, dtype=np.int8)
    out[: M.shape[0], : M.shape[1]] = M
    return out
