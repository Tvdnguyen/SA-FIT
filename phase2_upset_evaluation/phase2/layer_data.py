"""The library rows and the quantized data of one layer.

``LayerPool`` holds the library rows of a layer, grouped by PE and register, for
draws weighted by ``residency_cycles``. ``LayerData`` holds the clean
pre-activation, the quantized weight and input of the layer and the network
after it (``split_layer``). ``cooperands`` returns, for every cell an operand
upset corrupts, the INT8 value the struck operand multiplies there: the weight
``Wq[c_out, k]`` for an input-register upset, and the layer input at the cell's
receptive field ``Xq[c_in, h*s-p+ki, w*s-p+kj]`` for a weight-register upset,
with ``k`` the reduction index of the row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from torch import nn

REGISTERS = ("input", "weight", "partial_sum")
REG_INDEX = {r: i for i, r in enumerate(REGISTERS)}


# --------------------------------------------------------------------------- #
# Library pool of one layer                                                   #
# --------------------------------------------------------------------------- #
class LayerPool:
    """One layer's library entries, grouped by (PE, register) for weighted draws."""

    def __init__(self, *, pe_flat, reg_idx, residency, cell_offsets, cells,
                 n_total: int, n_pe: int, layer_idx: int = 0) -> None:
        pe_flat = np.asarray(pe_flat, np.int64)
        reg_idx = np.asarray(reg_idx, np.int64)
        residency = np.asarray(residency, np.float64)
        if residency.size and residency.min() < 1:
            raise ValueError("LayerPool: residency_cycles must be >= 1 on every row")
        self.layer_idx = int(layer_idx)
        self.n_total = int(n_total)
        self.n_pe = int(n_pe)
        self.cell_offsets = np.asarray(cell_offsets, np.int64)
        self.cells = np.asarray(cells, np.int64)
        self.n_cells = np.diff(self.cell_offsets)
        key = pe_flat * 3 + reg_idx
        self.order = np.argsort(key, kind="stable")
        ks = key[self.order]
        self.cum = np.cumsum(residency[self.order])
        G = self.n_pe * 3
        self.g_start = np.searchsorted(ks, np.arange(G), side="left")
        self.g_end = np.searchsorted(ks, np.arange(G), side="right")
        self.n_active = np.bincount(key, weights=residency, minlength=G).reshape(self.n_pe, 3)
        if (self.n_active > self.n_total + 1e-9).any():
            raise ValueError(
                f"LayerPool L{layer_idx}: N_active exceeds N_total={n_total}; "
                "the T_map and the library describe different runs")

    @classmethod
    def from_table(cls, table, *, n_total: int, pe_cols: int, n_pe: int,
                   shape: tuple, layer_idx: int) -> "LayerPool":
        pe_flat = (table["PE_r"].to_numpy().astype(np.int64) * pe_cols
                   + table["PE_c"].to_numpy().astype(np.int64))
        regs = table["register"].to_numpy(zero_copy_only=False)
        reg_idx = np.full(len(regs), -1, np.int64)
        for r, i in REG_INDEX.items():
            reg_idx[regs == r] = i
        if (reg_idx < 0).any():
            raise ValueError(f"LayerPool L{layer_idx}: unknown register value")
        mc = table["mask_coords"].combine_chunks()
        offs = mc.offsets.to_numpy().astype(np.int64)
        offs = offs - offs[0]
        vals = mc.flatten()
        c = vals.field("c").to_numpy().astype(np.int64)
        h = vals.field("h").to_numpy().astype(np.int64)
        w = vals.field("w").to_numpy().astype(np.int64)
        if len(shape) == 3:
            C, H, W = shape
            if c.size and (c.max() >= C or h.max() >= H or w.max() >= W):
                raise IndexError(f"LayerPool L{layer_idx}: mask coords exceed {shape}")
            cells = (c * H + h) * W + w
        else:
            if c.size and (w.max() >= shape[0] or c.max() > 0 or h.max() > 0):
                raise IndexError(f"LayerPool L{layer_idx}: Linear coords exceed {shape}")
            cells = w
        return cls(pe_flat=pe_flat, reg_idx=reg_idx,
                   residency=table["residency_cycles"].to_numpy(),
                   cell_offsets=offs, cells=cells, n_total=n_total, n_pe=n_pe,
                   layer_idx=layer_idx)

    def select_entry(self, pe: np.ndarray, reg_idx: int, u: np.ndarray) -> np.ndarray:
        g = np.asarray(pe, np.int64) * 3 + reg_idx
        s = self.g_start[g]
        e = self.g_end[g]
        if np.any(e <= s):
            raise ValueError("select_entry: drawn from a (PE, register) with no entries")
        base = np.where(s > 0, self.cum[np.maximum(s - 1, 0)], 0.0)
        target = base + np.asarray(u) * (self.cum[e - 1] - base)
        pos = np.clip(np.searchsorted(self.cum, target, side="right"), s, e - 1)
        return self.order[pos]

    def cells_of(self, entries: np.ndarray):
        lengths = self.n_cells[entries]
        rows = np.repeat(np.arange(len(entries)), lengths)
        before = np.cumsum(lengths) - lengths
        idx = np.repeat(self.cell_offsets[entries] - before, lengths) + np.arange(lengths.sum())
        return rows, self.cells[idx]


# --------------------------------------------------------------------------- #
# Layer data                                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class LayerData:
    Z: np.ndarray                 # (n_img, D) clean pre-activation
    shape: tuple                  # (C, H, W) or (features,)
    f2: Callable                  # (z batch tensor, image ids) -> logits
    AW: float                     # calib A * W
    z_sat: Optional[float]        # None on the final layer
    wq: np.ndarray                # (C_out, K) quantized weight
    xq: np.ndarray                # (n_img, C_in, H_in, W_in) or (n_img, K)
    geom: Optional[tuple] = None  # (C_in, kh, kw, sh, sw, ph, pw, dh, dw)


def cooperands(ld: LayerData, reg_idx: int, cells: np.ndarray, img: np.ndarray,
               k: np.ndarray) -> np.ndarray:
    """The INT8 value the struck operand multiplies at each corrupted cell."""
    if reg_idx == 0:
        ch = cells // (ld.shape[1] * ld.shape[2]) if ld.geom is not None else cells
        return ld.wq[ch, k].astype(np.int64)
    if reg_idx != 1:
        raise ValueError("cooperands: partial_sum has no co-operand")
    if ld.geom is None:
        return ld.xq[img, k].astype(np.int64)
    _C_in, kh, kw, sh, sw, ph, pw, dh, dw = ld.geom
    _, H, W = ld.shape
    h = (cells // W) % H
    w = cells % W
    ci = k // (kh * kw)
    ki = (k // kw) % kh
    kj = k % kw
    r = h * sh - ph + ki * dh
    c = w * sw - pw + kj * dw
    Hin, Win = ld.xq.shape[2], ld.xq.shape[3]
    inb = (r >= 0) & (r < Hin) & (c >= 0) & (c < Win)
    out = np.zeros(len(cells), np.int64)
    out[inb] = ld.xq[img[inb], ci[inb], r[inb], c[inb]]
    return out


def split_layer(twin: nn.Module, layer: int):
    """F1 up to the target and an F2 that also accepts the final layer (identity)."""
    from phase2.model_split import (CaptureF1, SubstitutionF2, enumerate_sa_layers,
                                    locate_sa_layer)

    if isinstance(twin, nn.Sequential):
        gemm = enumerate_sa_layers(twin)
        pos, target = gemm[layer]
        children = list(twin.children())
        F1 = nn.Sequential(*children[:pos + 1])
        rest = nn.Sequential(*children[pos + 1:])
        f2 = (lambda z, x: rest(z)) if len(rest) else (lambda z, x: z)
        return F1, f2, target, len(gemm), False
    parent, attr, target, _name, n = locate_sa_layer(twin, layer)
    F1 = CaptureF1(twin, target)
    if layer < n - 1:
        sub = SubstitutionF2(twin, parent, attr, target)
        return F1, (lambda z, x: sub(z, x)), target, n, True
    return F1, (lambda z, x: z), target, n, False
