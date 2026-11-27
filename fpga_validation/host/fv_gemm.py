"""Tiled GEMM of one layer, pass for pass as phase1/dataflows/{ws,input_stationary,output_stationary}.py.

The pass enumeration, the padding, the chunking of the streamed dimension and
the accumulation across passes reproduce the simulation drivers that built the
library and the exact evaluation, so a pass and a cycle named by a sample mean
the same thing here. Each pass runs on a backend:

  NumpyBackend  A_sub @ B_sub (fault-free reference, for the assembly gate)
  BoardBackend  the fv_core array on the PYNQ-Z2, through fv_pack's bus program

Only numpy is used.

GEMM layout (as phase1): C[M, N] = A[M, K] @ B[K, N], with M the output
positions and N the output channels for a convolution after im2col.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import fv_pack as fp


@dataclass(frozen=True)
class PassKey:
    """Coordinates of one pass, named as in the phase1 drivers' pass directories:
    WS pass_m{m}_k{k}_n{n}, IS pass_n{n}_m{m}_k{k}, OS pass_m{m}_n{n}_k{k}.
    ``m``/``n`` are tile or chunk indices, ``k`` the K tile or K chunk."""
    m: int
    k: int
    n: int


def _pad(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, np.int8)
    out[: x.shape[0], : x.shape[1]] = x
    return out


class NumpyBackend:
    def run(self, df, A_sub, B_sub, rows, cols, upset=None):
        if upset is not None:
            raise ValueError("the numpy backend has no fault model")
        return A_sub.astype(np.int32) @ B_sub.astype(np.int32)


class BoardBackend:
    """Runs a pass on fv_core through an object with read(offset) and
    write(offset, value) on byte offsets, e.g. pynq.MMIO(0x43C00000, 0x200000)."""

    def __init__(self, mmio, timeout_polls: int = 1_000_000):
        self.mmio = mmio
        self.timeout_polls = timeout_polls
        self.passes = 0

    def execute(self, ops) -> list[int]:
        out = []
        for op, addr, val in ops:
            off = addr * 4
            if op == fp.OP_WRITE:
                self.mmio.write(off, val)
            elif op == fp.OP_START:
                self.mmio.write(off, val)
                for _ in range(self.timeout_polls):
                    st = self.mmio.read(off)
                    if st & 0x4:
                        raise RuntimeError("fv_core reports a length error")
                    if (st & 0x2) and not (st & 0x1):
                        break
                else:
                    raise RuntimeError("pass did not finish")
                self.passes += 1
            else:
                out.append(self.mmio.read(off) & 0xFFFFFFFF)
        return out

    def run(self, df, A_sub, B_sub, rows, cols, upset=None):
        ops = fp.program(df, A_sub, B_sub, rows, cols, upset)
        words = self.execute(ops)
        return fp.unpack_output(df, words, rows, cols, fp.tile_length(df, A_sub, B_sub))


def passes(df: str, A: np.ndarray, B: np.ndarray, rows: int, cols: int, chunk: int = 64):
    """Yield (PassKey, A_sub, B_sub, placement) in the drivers' order.

    ``placement`` is (row slice of C_padded, column slice of C_padded, number of
    valid rows or columns of the tile output) used by ``gemm`` to accumulate."""
    M, K = A.shape
    _, N = B.shape
    if df == "WS":
        K_pad = math.ceil(K / rows) * rows
        N_pad = math.ceil(N / cols) * cols
        Ap, Bp = _pad(A, (M, K_pad)), _pad(B, (K_pad, N_pad))
        mc = min(M, chunk)
        for mi in range(math.ceil(M / mc)):
            m0, m1 = mi * mc, min(mi * mc + mc, M)
            Am = np.zeros((mc, K_pad), np.int8)
            Am[: m1 - m0] = Ap[m0:m1]
            for ki in range(K_pad // rows):
                A_sub = Am[:, ki * rows:(ki + 1) * rows]
                for ni in range(N_pad // cols):
                    B_sub = Bp[ki * rows:(ki + 1) * rows, ni * cols:(ni + 1) * cols]
                    yield PassKey(mi, ki, ni), A_sub, B_sub, ("rows", m0, m1, ni * cols, (ni + 1) * cols)
    elif df == "IS":
        M_pad = math.ceil(M / rows) * rows
        K_pad = math.ceil(K / cols) * cols
        Ap, Bp = _pad(A, (M_pad, K_pad)), _pad(B, (K_pad, N))
        nc = min(N, chunk)
        for ni in range(math.ceil(N / nc)):
            n0, n1 = ni * nc, min(ni * nc + nc, N)
            Bn = np.zeros((K_pad, nc), np.int8)
            Bn[:, : n1 - n0] = Bp[:, n0:n1]
            for mi in range(M_pad // rows):
                for ki in range(K_pad // cols):
                    A_sub = Ap[mi * rows:(mi + 1) * rows, ki * cols:(ki + 1) * cols]
                    B_sub = Bn[ki * cols:(ki + 1) * cols, :]
                    yield PassKey(mi, ki, ni), A_sub, B_sub, ("cols", mi * rows, (mi + 1) * rows, n0, n1)
    elif df == "OS":
        M_pad = math.ceil(M / rows) * rows
        N_pad = math.ceil(N / cols) * cols
        Ap, Bp = _pad(A, (M_pad, K)), _pad(B, (K, N_pad))
        kc = min(K, chunk)
        for mi in range(M_pad // rows):
            for ni in range(N_pad // cols):
                for ki in range(math.ceil(K / kc)):
                    k0, k1 = ki * kc, min(ki * kc + kc, K)
                    A_sub = np.zeros((rows, kc), np.int8)
                    A_sub[:, : k1 - k0] = Ap[mi * rows:(mi + 1) * rows, k0:k1]
                    B_sub = np.zeros((kc, cols), np.int8)
                    B_sub[: k1 - k0, :] = Bp[k0:k1, ni * cols:(ni + 1) * cols]
                    yield PassKey(mi, ki, ni), A_sub, B_sub, ("all", mi * rows, (mi + 1) * rows, ni * cols, (ni + 1) * cols)
    else:
        raise ValueError(f"unknown dataflow {df!r}")


def gemm(df: str, A: np.ndarray, B: np.ndarray, rows: int, cols: int, backend,
         chunk: int = 64, upset_at: tuple[PassKey, fp.Upset] | None = None,
         other_backend=None) -> np.ndarray:
    """C = A @ B on the backend, with at most one upset in one pass.

    With ``other_backend``, only the struck pass runs on ``backend`` and every
    other (fault-free) pass on ``other_backend``."""
    if A.dtype != np.int8 or B.dtype != np.int8:
        raise TypeError("A and B must be int8")
    M, K = A.shape
    _, N = B.shape
    if df == "WS":
        Cp = np.zeros((M, math.ceil(N / cols) * cols), np.int32)
    elif df == "IS":
        Cp = np.zeros((math.ceil(M / rows) * rows, N), np.int32)
    else:
        Cp = np.zeros((math.ceil(M / rows) * rows, math.ceil(N / cols) * cols), np.int32)
    hit = 0
    for key, A_sub, B_sub, (kind, r0, r1, c0, c1) in passes(df, A, B, rows, cols, chunk):
        up = None
        if upset_at is not None and key == upset_at[0]:
            up = upset_at[1]
            hit += 1
        be = backend if (other_backend is None or up is not None) else other_backend
        O = be.run(df, A_sub, B_sub, rows, cols, up).astype(np.int32)
        if kind == "rows":
            Cp[r0:r1, c0:c1] += O[: r1 - r0]
        elif kind == "cols":
            Cp[r0:r1, c0:c1] += O[:, : c1 - c0]
        else:
            Cp[r0:r1, c0:c1] += O
    if upset_at is not None and hit != 1:
        raise ValueError(f"pass {upset_at[0]} is not a pass of this GEMM")
    return Cp[:M, :N]
