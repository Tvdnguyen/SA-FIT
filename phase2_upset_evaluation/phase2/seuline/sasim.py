"""Cycle-accurate model of one systolic-array pass under a single-event multi-register upset.

The model follows the RTL of ``phase1_fault_library/rtl/pe/pe_<df>_mfault.v``, the
array wiring of ``sa_<df>_mfault.v`` and the stimulus schedule of ``tb_sa_<df>.v``:
posedge ``cycle_idx`` 1 loads (WS weights, IS inputs) or clears (OS), and the
``k``-th compute posedge has ``cycle_idx = k + 2``. An event acts at one compute
posedge. At that edge each struck PE sees

  * a transient on its streaming operand wire (``wire`` 0: the input side, WS and
    OS ``a_in``; ``wire`` 1: the weight side, IS ``w_in`` and OS ``b_in``): the
    multiplier reads ``value`` and the forwarding register latches it;
  * XOR masks on its registers: ``m0`` on the input-side register, ``m1`` on the
    weight-side register, ``m2`` on the accumulator. A held operand (WS ``w_reg``,
    IS ``in_reg``) is flipped before the multiply of that edge and keeps the flip;
    a forwarding register latches ``operand ^ mask``; the accumulator latches
    ``mac ^ m2``, so its flip acts on the MAC already changed by any operand
    corruption of the same edge.

Operands are INT8 two's complement, the accumulator INT32 with wrap-around, as in
the RTL. ``simulate(..., event=None)`` is the golden pass and must equal the
integer GEMM of the tile; the event model is checked bit-exact against the RTL
injector ``phase1.fault_mapping.mfault.run_event`` by ``tests/seuline/test_gate_sasim.py``.

Tile shapes (``TileDims`` of phase 1): WS ``A`` (M_TILE, R), ``B`` (R, C), out
(M_TILE, C); IS ``A`` (R, C), ``B`` (C, N_TILE), out (R, N_TILE); OS ``A`` (R, K_TILE),
``B`` (K_TILE, C), out (R, C).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Strike:
    pe_r: int
    pe_c: int
    m0: int = 0
    m1: int = 0
    m2: int = 0
    wire: int | None = None
    value: int = 0


@dataclass(frozen=True)
class Event:
    cycle: int
    strikes: tuple = field(default_factory=tuple)


def wrap8(x):
    return ((np.asarray(x, np.int64) + 128) % 256) - 128


def wrap32(x):
    return ((np.asarray(x, np.int64) + 2 ** 31) % 2 ** 32) - 2 ** 31


def xor8(v, m):
    return wrap8((np.asarray(v, np.int64) & 0xFF) ^ (np.asarray(m, np.int64) & 0xFF))


def xor32(v, m):
    return wrap32((np.asarray(v, np.int64) & 0xFFFFFFFF) ^ (np.asarray(m, np.int64) & 0xFFFFFFFF))


def _controls(R: int, C: int, event: Event | None, cycle_idx: int):
    """Per-PE masks, wire enables and wire values of one posedge."""
    m0 = np.zeros((R, C), np.int64)
    m1 = np.zeros((R, C), np.int64)
    m2 = np.zeros((R, C), np.int64)
    w0 = np.zeros((R, C), bool)
    w1 = np.zeros((R, C), bool)
    v0 = np.zeros((R, C), np.int64)
    v1 = np.zeros((R, C), np.int64)
    if event is not None and event.cycle == cycle_idx:
        for s in event.strikes:
            if not (0 <= s.pe_r < R and 0 <= s.pe_c < C):
                raise ValueError(f"strike at PE({s.pe_r},{s.pe_c}) outside a {R}x{C} array")
            m0[s.pe_r, s.pe_c] ^= s.m0 & 0xFF
            m1[s.pe_r, s.pe_c] ^= s.m1 & 0xFF
            m2[s.pe_r, s.pe_c] ^= s.m2 & 0xFFFFFFFF
            if s.wire == 0:
                w0[s.pe_r, s.pe_c] = True
                v0[s.pe_r, s.pe_c] = int(wrap8(s.value))
            elif s.wire == 1:
                w1[s.pe_r, s.pe_c] = True
                v1[s.pe_r, s.pe_c] = int(wrap8(s.value))
    return m0, m1, m2, w0, w1, v0, v1


def _ws(A, B, R, C, event, tr=None):
    T = A.shape[0]
    w = wrap8(B).astype(np.int64)
    a_reg = np.zeros((R, C), np.int64)
    psum = np.zeros((R, C), np.int64)
    out = np.zeros((T, C), np.int64)
    rows = np.arange(R)
    for k in range(T + R + C - 2):
        m0, m1, m2, w0, _w1, v0, _v1 = _controls(R, C, event, k + 2)
        a_in = np.zeros((R, C), np.int64)
        a_in[:, 1:] = a_reg[:, :-1]
        s = k - rows
        ok = (s >= 0) & (s < T)
        a_in[ok, 0] = A[s[ok], rows[ok]]
        psum_in = np.zeros((R, C), np.int64)
        psum_in[1:, :] = psum[:-1, :]
        a_eff = np.where(w0, v0, a_in)
        w_eff = xor8(w, m1)
        mac = wrap32(a_eff * w_eff + psum_in)
        if tr is not None:
            tr.append((a_eff.copy(), w.copy(), mac.copy()))
        a_reg = xor8(a_eff, m0)
        w = w_eff
        psum = xor32(mac, m2)
        for c in range(C):
            m = k - (R - 1) - c
            if 0 <= m < T:
                out[m, c] = psum[R - 1, c]
    return out


def _is(A, B, R, C, event, tr=None):
    T = B.shape[1]
    inr = wrap8(A).astype(np.int64)
    w_reg = np.zeros((R, C), np.int64)
    psum = np.zeros((R, C), np.int64)
    out = np.zeros((R, T), np.int64)
    cols = np.arange(C)
    for k in range(T + R + C - 2):
        m0, m1, m2, _w0, w1, _v0, v1 = _controls(R, C, event, k + 2)
        w_in = np.zeros((R, C), np.int64)
        w_in[1:, :] = w_reg[:-1, :]
        j = k - cols
        ok = (j >= 0) & (j < T)
        w_in[0, ok] = B[cols[ok], j[ok]]
        psum_in = np.zeros((R, C), np.int64)
        psum_in[:, 1:] = psum[:, :-1]
        in_eff = xor8(inr, m0)
        w_eff = np.where(w1, v1, w_in)
        mac = wrap32(in_eff * w_eff + psum_in)
        if tr is not None:
            tr.append((inr.copy(), w_eff.copy(), mac.copy()))
        inr = in_eff
        w_reg = xor8(w_eff, m1)
        psum = xor32(mac, m2)
        for r in range(R):
            jj = k - r - (C - 1)
            if 0 <= jj < T:
                out[r, jj] = psum[r, C - 1]
    return out


def _os(A, B, R, C, event, tr=None):
    T = A.shape[1]
    a_reg = np.zeros((R, C), np.int64)
    b_reg = np.zeros((R, C), np.int64)
    psum = np.zeros((R, C), np.int64)
    rows = np.arange(R)
    cols = np.arange(C)
    for k in range(T + R + C - 2):
        m0, m1, m2, w0, w1, v0, v1 = _controls(R, C, event, k + 2)
        a_in = np.zeros((R, C), np.int64)
        a_in[:, 1:] = a_reg[:, :-1]
        kr = k - rows
        ok = (kr >= 0) & (kr < T)
        a_in[ok, 0] = A[rows[ok], kr[ok]]
        b_in = np.zeros((R, C), np.int64)
        b_in[1:, :] = b_reg[:-1, :]
        kc = k - cols
        ok = (kc >= 0) & (kc < T)
        b_in[0, ok] = B[kc[ok], cols[ok]]
        a_eff = np.where(w0, v0, a_in)
        b_eff = np.where(w1, v1, b_in)
        mac = wrap32(a_eff * b_eff + psum)
        if tr is not None:
            tr.append((a_eff.copy(), b_eff.copy(), mac.copy()))
        a_reg = xor8(a_eff, m0)
        b_reg = xor8(b_eff, m1)
        psum = xor32(mac, m2)
    return psum.copy()


def simulate(df: str, A: np.ndarray, B: np.ndarray, R: int, C: int, event: Event | None = None,
             trace: bool = False):
    """The INT32 output tile of one pass (golden when ``event`` is None).

    With ``trace`` it also returns, per compute edge ``k`` (``cycle_idx = k + 2``) and PE,
    the three values the masks ``m0``, ``m1``, ``m2`` of that edge would act on, as an
    array ``(n_edges, 3, R, C)``: the value the input-side register latches or holds,
    the same for the weight side, and the MAC the accumulator latches.
    """
    A = np.asarray(A, np.int64)
    B = np.asarray(B, np.int64)
    fn = {"WS": _ws, "IS": _is, "OS": _os}.get(df)
    if fn is None:
        raise ValueError(f"unknown dataflow {df!r}")
    if not trace:
        return fn(A, B, R, C, event)
    tr = []
    out = fn(A, B, R, C, event, tr)
    return out, np.stack([np.stack(t) for t in tr])
