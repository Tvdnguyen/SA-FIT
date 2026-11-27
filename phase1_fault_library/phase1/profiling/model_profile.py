"""Model-level Active Cycle Profiling driver.

For a given (model, dataflow, PE_size, input), produce one `TMap` per
Conv2d / Linear layer in the model. Other layer types (ReLU, MaxPool,
Flatten, Requantize, residual Add, ...) are skipped: only Conv/FC compute
runs on the SA and only those layers carry MAC-level fault entries.

Architecture-agnostic: uses PyTorch forward pre-hooks to capture the input
tensor handed to each Conv2d / Linear, regardless of whether the model is a
plain `nn.Sequential` (LeNet-5, TrafficSignNet) or a custom `nn.Module` with
residual connections (SmallResNet).

For every captured layer:
  1. Cast captured input to INT8 (already integer-valued because the model
     uses INT-valued weights + Requantize between layers).
  2. Run `conv2d_via_sa` / `linear_via_sa` with vcd_dir set so the dataflow
     plugin dumps one VCD per tile pass.
  3. Compute the same op via PyTorch `F.conv2d` / `F.linear` on INT32-cast
     tensors → reference.
  4. Assert SA == reference bit-exact (regression safeguard).
  5. Build a `TMap` from the VCD passes and return it.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..conv2d import conv2d_via_sa
from ..dataflows.base import DataflowPlugin
from ..linear import linear_via_sa
from .active_cycles import build_tmap
from .tmap import TMap


@dataclass
class LayerProfile:
    """Profiling result for one Conv2d or Linear layer."""

    layer_idx: int                 # 0-based among the Conv/FC layers (in traversal order)
    layer_name: str                # PyTorch module name path, e.g. "block1.conv2"
    layer_type: str                # "Conv2d" or "Linear"
    in_shape: tuple                # numpy shape of the captured input
    out_shape: tuple               # numpy shape of the SA output
    gemm_M: int                    # GEMM-equivalent dims (after im2col for Conv)
    gemm_K: int
    gemm_N: int
    tmap: TMap                     # active cycles per PE
    tmap_path: Path | None = None  # where the TMap was serialized
    bit_exact: bool = False        # SA vs PyTorch reference

    @property
    def expected_active(self) -> int:
        return self.gemm_M * self.gemm_K * self.gemm_N

    @property
    def total_active(self) -> int:
        return self.tmap.total_active()


@dataclass
class ModelProfile:
    """Aggregate result: per-layer profiles + per-model metadata."""

    model_name: str
    dataflow: str
    pe_rows: int
    pe_cols: int
    input_shape: tuple
    layers: list[LayerProfile] = field(default_factory=list)

    @property
    def all_bit_exact(self) -> bool:
        return all(L.bit_exact for L in self.layers)

    @property
    def all_active_counts_ok(self) -> bool:
        return all(L.total_active == L.expected_active for L in self.layers)


# ---------- input integerization helper ------------------------------------


def _to_int8(t: torch.Tensor) -> np.ndarray:
    """A model uses INT-valued floats; convert to INT8 with a defensive clamp."""
    arr = t.detach().cpu().numpy()
    arr = np.round(arr)
    if (arr < -128).any() or (arr > 127).any():
        raise ValueError(
            f"Layer input out of INT8 range [{arr.min()}, {arr.max()}]. "
            "Tighten the upstream Requantize shifts."
        )
    return arr.astype(np.int8)


# ---------- per-layer SA + reference dispatch ------------------------------


def _profile_conv(
    layer: nn.Conv2d,
    x_int8: np.ndarray,
    *,
    dataflow: DataflowPlugin,
    pe_rows: int,
    pe_cols: int,
    work_dir: Path,
    vcd_dir: Path,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Run conv on SA + PyTorch reference; return (sa_out, ref_out, (M,K,N))."""
    weight = layer.weight.detach().cpu().numpy().round().astype(np.int8)
    bias = (
        layer.bias.detach().cpu().numpy().round().astype(np.int32)
        if layer.bias is not None else None
    )
    sh, sw = layer.stride if isinstance(layer.stride, tuple) else (layer.stride, layer.stride)
    ph, pw = layer.padding if isinstance(layer.padding, tuple) else (layer.padding, layer.padding)

    if (sh, sw) != (sh, sw) or sh != sw:
        pass  # allow rectangular; both passed through to conv2d_via_sa as tuple

    sa_out = conv2d_via_sa(
        x_int8, weight, bias,
        stride=(sh, sw), padding=(ph, pw),
        pe_rows=pe_rows, pe_cols=pe_cols,
        work_dir=work_dir, dataflow=dataflow,
        vcd_dir=vcd_dir,
    )

    # Reference via F.conv2d on int32-cast tensors.
    x_t = torch.from_numpy(x_int8).to(torch.int32).to(torch.float64)
    w_t = torch.from_numpy(weight).to(torch.int32).to(torch.float64)
    b_t = (
        torch.from_numpy(bias).to(torch.float64) if bias is not None else None
    )
    ref_t = F.conv2d(x_t, w_t, bias=b_t, stride=(sh, sw), padding=(ph, pw))
    ref_out = ref_t.numpy().round().astype(np.int32)

    # GEMM-equivalent dims after im2col.
    N, _, H_out, W_out = sa_out.shape
    C_out, C_in, kH, kW = weight.shape
    M = N * H_out * W_out
    K = C_in * kH * kW
    N_dim = C_out
    return sa_out, ref_out, (M, K, N_dim)


def _profile_linear(
    layer: nn.Linear,
    x_int8: np.ndarray,
    *,
    dataflow: DataflowPlugin,
    pe_rows: int,
    pe_cols: int,
    work_dir: Path,
    vcd_dir: Path,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    weight = layer.weight.detach().cpu().numpy().round().astype(np.int8)
    bias = (
        layer.bias.detach().cpu().numpy().round().astype(np.int32)
        if layer.bias is not None else None
    )

    sa_out = linear_via_sa(
        x_int8, weight, bias,
        pe_rows=pe_rows, pe_cols=pe_cols,
        work_dir=work_dir, dataflow=dataflow,
        vcd_dir=vcd_dir,
    )

    # Reference via F.linear on int32-cast tensors.
    x_t = torch.from_numpy(x_int8).to(torch.int32).to(torch.float64)
    w_t = torch.from_numpy(weight).to(torch.int32).to(torch.float64)
    b_t = torch.from_numpy(bias).to(torch.float64) if bias is not None else None
    ref_t = F.linear(x_t, w_t, b_t)
    ref_out = ref_t.numpy().round().astype(np.int32)

    N, _ = sa_out.shape
    out_features, in_features = weight.shape
    return sa_out, ref_out, (N, in_features, out_features)


# ---------- public entry ----------------------------------------------------


def profile_model(
    model: nn.Module,
    x: torch.Tensor,
    *,
    model_name: str,
    dataflow: DataflowPlugin,
    pe_rows: int,
    pe_cols: int,
    work_dir: Path,
    out_dir: Path,
    layer_filter: Callable[[str, nn.Module], bool] | None = None,
    only: set[int] | None = None,
) -> ModelProfile:
    """Walk `model`, profile every Conv2d / Linear, save TMaps under `out_dir`.

    `x` is the dummy forward input (any INT-valued tensor of the right shape;
    Phase 1 doesn't care about classification accuracy). The hook captures the
    actual tensor each Conv/Linear receives during the forward pass.

    `layer_filter(name, module) -> bool` lets callers skip layers (e.g. for a
    quick smoke test); default = include every Conv2d / Linear.
    `only` profiles just those layer indices (counted over every Conv / Linear in forward
    order, so an index means the same layer whatever `only` holds); default = all.
    """
    if layer_filter is None:
        def layer_filter(name, m):  # noqa: E306
            return isinstance(m, (nn.Conv2d, nn.Linear))

    # Order Conv/Linear layers by their first forward invocation, not by the
    # arbitrary `named_modules()` traversal order.
    targets: list[tuple[str, nn.Module]] = [
        (name, m) for name, m in model.named_modules() if layer_filter(name, m)
    ]
    captured_inputs: dict[str, torch.Tensor] = {}
    forward_order: list[str] = []
    handles = []

    def make_pre_hook(name: str):
        def _hook(_mod, inputs):
            if name not in captured_inputs:
                captured_inputs[name] = inputs[0].detach().clone()
                forward_order.append(name)
        return _hook

    for name, m in targets:
        handles.append(m.register_forward_pre_hook(make_pre_hook(name)))

    try:
        model.eval()
        with torch.no_grad():
            model(x)
    finally:
        for h in handles:
            h.remove()

    # Reset / prepare output dirs.
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = ModelProfile(
        model_name=model_name,
        dataflow=dataflow.name,
        pe_rows=pe_rows,
        pe_cols=pe_cols,
        input_shape=tuple(x.shape),
    )
    target_modules = dict(targets)

    for idx, name in enumerate(forward_order):
        if only is not None and idx not in only:
            continue
        m = target_modules[name]
        x_in = captured_inputs[name]
        x_int8 = _to_int8(x_in)

        layer_tag = f"L{idx:02d}_{type(m).__name__}_{name.replace('.', '_')}"
        layer_work = work_dir / layer_tag
        layer_vcd = work_dir / layer_tag / "vcd"
        layer_work.mkdir(parents=True, exist_ok=True)

        if isinstance(m, nn.Conv2d):
            sa_out, ref_out, (gM, gK, gN) = _profile_conv(
                m, x_int8,
                dataflow=dataflow,
                pe_rows=pe_rows, pe_cols=pe_cols,
                work_dir=layer_work, vcd_dir=layer_vcd,
            )
        else:
            sa_out, ref_out, (gM, gK, gN) = _profile_linear(
                m, x_int8,
                dataflow=dataflow,
                pe_rows=pe_rows, pe_cols=pe_cols,
                work_dir=layer_work, vcd_dir=layer_vcd,
            )

        bit_exact = bool(np.array_equal(sa_out, ref_out))

        passes = sorted(layer_vcd.glob("pass_*.vcd"))
        tmap = build_tmap(
            passes,
            dataflow=dataflow.name,
            pe_rows=pe_rows,
            pe_cols=pe_cols,
            meta={
                "model": model_name,
                "layer_idx": idx,
                "layer_name": name,
                "layer_type": type(m).__name__,
                "in_shape": list(x_int8.shape),
                "out_shape": list(sa_out.shape),
                "gemm_M": gM, "gemm_K": gK, "gemm_N": gN,
                "PE_ROWS": pe_rows, "PE_COLS": pe_cols,
            },
        )
        tmap_path = out_dir / f"{layer_tag}.json.gz"
        tmap.to_json(tmap_path)

        # Cleanup the heavy VCD dump now that T_map is materialized.
        if layer_vcd.exists():
            shutil.rmtree(layer_vcd, ignore_errors=True)

        profile.layers.append(
            LayerProfile(
                layer_idx=idx,
                layer_name=name,
                layer_type=type(m).__name__,
                in_shape=tuple(x_int8.shape),
                out_shape=tuple(sa_out.shape),
                gemm_M=gM, gemm_K=gK, gemm_N=gN,
                tmap=tmap,
                tmap_path=tmap_path,
                bit_exact=bit_exact,
            )
        )

    return profile
