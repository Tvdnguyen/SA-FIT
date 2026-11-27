"""Single-bit upsets of one register-cycle of a layer, evaluated exactly.

A register holds a value at every compute edge, and whether a flip of it can reach
an output depends on the schedule, not on the values (the ACE rule of AVF analysis):
a zero activation in a forwarding register becomes non-zero when a bit flips, and a
partial sum passing through a PE whose own operand is zero still carries the
upstream sum. For one register-cycle, ``judge_sample`` gives

  * ``ace``: a flip reaches a valid layer output when every operand of the pass is
    non-zero (one ``sasim`` run on an all-ones tile, padding included), the
    schedule-based liveness;
  * the points of its single-bit upsets: an operand at its 8 bits with the sign its
    value at that edge gives, the accumulator at its 32 bits with the sign of the MAC
    it latches, and the accumulator at the other sign.

The outcome of a flip is taken from ``sasim`` (bit-exact with the RTL): an operand flip
moves the output tile by ``(v' - v) * U`` with ``U`` the response to the bit-0 flip,
checked on the MSB flip of every sample; an accumulator flip moves the one output cell
of that partial sum by ``(X ^ 2^b) - X``. The change is placed on the layer's cells and
judged by F2 with the rails, as in ``events``. ``Golden`` holds the fault-free tiles and
traces of the passes, ``psum_cell`` the output cell an accumulator holds.
"""

from __future__ import annotations


import numpy as np

from phase2.seuline.events import Layer
from phase2.seuline.sasim import Event, Strike, simulate, wrap32, xor8, xor32

WIDTH = (8, 8, 32)


def psum_cell(df: str, k: int, r: int, c: int, T: int):
    """Tile coordinates of the output a PE's accumulator holds at compute edge ``k``, or None."""
    if df == "WS":
        m = k - r - c
        return (m, c) if 0 <= m < T else None
    if df == "IS":
        j = k - r - c
        return (r, j) if 0 <= j < T else None
    return (r, c)


def _strike(reg: int, r: int, c: int, mask: int) -> Strike:
    m = [0, 0, 0]
    m[reg] = mask
    return Strike(r, c, m0=m[0], m1=m[1], m2=m[2])


class Golden:
    """Golden tiles and traces of the passes of a layer, on the image data and on all-ones data."""

    def __init__(self, lay: Layer):
        self.lay = lay
        self._tr = {}
        self._ones = {}

    def trace(self, img: int, p: int):
        key = (img, p)
        if key not in self._tr:
            a, b, g, off, M = self.lay.tile(img, p)
            _out, tr = simulate(self.lay.df, a, b, self.lay.R, self.lay.C, trace=True)
            self._tr[key] = tr
            if len(self._tr) > 2048:
                self._tr.pop(next(iter(self._tr)))
        return self._tr[key]

    def ones(self, shape_a, shape_b):
        key = (shape_a, shape_b)
        if key not in self._ones:
            a1, b1 = np.ones(shape_a, np.int64), np.ones(shape_b, np.int64)
            self._ones[key] = (a1, b1, simulate(self.lay.df, a1, b1, self.lay.R, self.lay.C))
        return self._ones[key]


def judge_sample(lay: Layer, gold: Golden, img: int, p: int, k: int, r: int, c: int, reg: int):
    """Points ``(sign-exact bits, both-sign bits)`` and flags of one register-cycle.

    Returns ``(points, meta)``: ``points`` lists ``(kind, bit, sign, cells, delta)`` with
    kind 0 the exact flip and kind 1 an accumulator flip of the other sign; ``meta``
    holds ``ace``, ``linear`` and the value the register holds.
    """
    df, R, C = lay.df, lay.R, lay.C
    a, b, g, off, M = lay.tile(img, p)
    tr = gold.trace(img, p)
    local = k + 2
    v = int(tr[k, reg, r, c])
    a1, b1, g1 = gold.ones(a.shape, b.shape)
    pts = []
    if reg == 2:
        T = g.shape[0] if df == "WS" else (g.shape[1] if df == "IS" else None)
        cell = psum_cell(df, k, r, c, T if T is not None else 0)
        ace = False
        if cell is not None:
            d = np.zeros_like(g)
            d[cell] = 1
            ace = bool(lay.cells(d, off, M)[0].size)
            # The rest of the accumulation adds modulo 2^32, so the output moves by
            # wrap32(G + delta) - G: a bit-31 flip can land on either rail.
            G = int(g[cell])
            for bit in range(32):
                se = 1 if int(xor32(v, 1 << bit)) - v > 0 else -1
                for sign in (1, -1):
                    dd = np.zeros_like(g)
                    dd[cell] = int(wrap32(G + sign * (1 << bit))) - G
                    cells, dv = lay.cells(dd, off, M)
                    pts.append((0 if sign == se else 1, bit, sign, cells, dv))
        return pts, {"ace": ace, "linear": True, "value": v}
    d1 = simulate(df, a1, b1, R, C, Event(local, (_strike(reg, r, c, 1),))) - g1
    ace = bool(lay.cells(d1, off, M)[0].size)
    d0 = simulate(df, a, b, R, C, Event(local, (_strike(reg, r, c, 1),))) - g
    dv0 = int(xor8(v, 1)) - v
    U = d0 // dv0
    dmsb = simulate(df, a, b, R, C, Event(local, (_strike(reg, r, c, 128),))) - g
    linear = bool(np.array_equal(d0, dv0 * U) and np.array_equal(dmsb, (int(xor8(v, 128)) - v) * U))
    for bit in range(8):
        if linear:
            dd = (int(xor8(v, 1 << bit)) - v) * U
        else:
            dd = simulate(df, a, b, R, C, Event(local, (_strike(reg, r, c, 1 << bit),))) - g
        cells, dv = lay.cells(dd, off, M)
        pts.append((0, bit, int(np.sign(int(xor8(v, 1 << bit)) - v)), cells, dv))
    return pts, {"ace": ace, "linear": linear, "value": v}
