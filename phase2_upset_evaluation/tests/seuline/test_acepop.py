"""ACE set: the closed form equals sasim flipping every register-cycle of an all-ones pass.

``acepop.ace_mask`` gives, for one pass, which (edge, register, PE) can change a valid
output of the layer. ``sasim`` (bit-exact with the RTL) flipping bit 0 of each of
them on all-ones operands, padding included, must change a valid output exactly for
those, on full tiles and on tiles that the layer covers only in part. Each test names
the wrong implementation it catches.
"""

from __future__ import annotations

import numpy as np
import pytest

from phase2.seuline.acepop import HELD, ace_mask, gate_change, gate_mask
from phase2.seuline.sasim import Event, Strike, simulate


def _shapes(df, T, R, C):
    return {"WS": ((T, R), (R, C)), "IS": ((R, C), (C, T)), "OS": ((R, T), (T, C))}[df]


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("R,C,T", [(4, 4, 6), (4, 6, 5)])
@pytest.mark.parametrize("partial", [False, True])
def test_closed_form_equals_replay(df, R, C, T, partial):
    # Wrong: a held operand treated as forwarded (or the reverse), a forwarded value that
    # counts the PE's own output, an accumulator outside the tile counted live, or the
    # padded rows / columns of a partial tile counted as outputs.
    sa, sb = _shapes(df, T, R, C)
    a1, b1 = np.ones(sa, np.int64), np.ones(sb, np.int64)
    g = simulate(df, a1, b1, R, C)
    rows_t, cols_t = g.shape
    vrow, vcol = (rows_t - 1, cols_t - 2) if partial else (rows_t, cols_t)
    mask = ace_mask(df, T, R, C, vrow, vcol)
    bad = []
    for k in range(T + R + C - 2):
        for reg in range(3):
            for r in range(R):
                for c in range(C):
                    m = [0, 0, 0]
                    m[reg] = 1
                    d = simulate(df, a1, b1, R, C, Event(k + 2, (Strike(r, c, m0=m[0], m1=m[1], m2=m[2]),))) - g
                    live = bool(d[:vrow, :vcol].any())
                    if live != bool(mask[k, reg, r, c]):
                        bad.append((k, reg, r, c, live))
    assert not bad, f"{len(bad)} register-cycles differ; first {bad[:5]}"


def _strike(reg, r, c, mask):
    m = [0, 0, 0]
    m[reg] = mask
    return Strike(r, c, m0=m[0], m1=m[1], m2=m[2])


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
def test_injector_ignores_the_load_clear_cycle(df):
    # Why the gate stratum exists: an event at cycle_idx 1 changes nothing in sasim (bit-exact with the RTL,
    # whose load / clear branch drops the mask). Wrong: ace_mask silently covering that cycle.
    R, C, T = 4, 4, 5
    sa, sb = _shapes(df, T, R, C)
    rng = np.random.default_rng(1)
    a = rng.integers(1, 128, sa) * rng.choice([-1, 1], sa)
    b = rng.integers(1, 128, sb) * rng.choice([-1, 1], sb)
    g = simulate(df, a, b, R, C)
    for reg in range(3):
        for r in range(R):
            for c in range(C):
                assert np.array_equal(simulate(df, a, b, R, C, Event(1, (_strike(reg, r, c, 1),))), g)


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("seed", range(5))
def test_gate_change_equals_flip_before_first_use(df, seed):
    # A PE with r + c >= 1 does not use its held register at compute edge 0 (no data has reached it), so a
    # flip there through the injector model is the load / clear-cycle upset. Wrong: the OS start value taken
    # as the clean MAC instead of 0, the stationary operand flipped in the wrong tile or at the wrong index,
    # or the accumulator flip not wrapped at bit 31.
    R, C, T = 4, 5, 6
    sa, sb = _shapes(df, T, R, C)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 128, sa) * rng.choice([-1, 1], sa)
    b = rng.integers(1, 128, sb) * rng.choice([-1, 1], sb)
    g = simulate(df, a, b, R, C)
    reg = HELD[df]
    bad = []
    for bit in range(32 if reg == 2 else 8):
        for r in range(R):
            for c in range(C):
                if r + c == 0:
                    continue
                want = simulate(df, a, b, R, C, Event(2, (_strike(reg, r, c, 1 << bit),))) - g
                if not np.array_equal(gate_change(df, a, b, g, R, C, r, c, bit), want):
                    bad.append((bit, r, c))
    assert not bad, f"{len(bad)} gate flips differ from the edge-0 flip; first {bad[:5]}"


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("partial", [False, True])
def test_gate_mask_equals_replay(df, partial):
    # Wrong: a held register counted live although its whole row / column of outputs is padding.
    R, C, T = 4, 6, 5
    sa, sb = _shapes(df, T, R, C)
    a1, b1 = np.ones(sa, np.int64), np.ones(sb, np.int64)
    g = simulate(df, a1, b1, R, C)
    rows_t, cols_t = g.shape
    vrow, vcol = (rows_t - 1, cols_t - 2) if partial else (rows_t, cols_t)
    mask = gate_mask(df, T, R, C, vrow, vcol)
    for r in range(R):
        for c in range(C):
            live = bool(gate_change(df, a1, b1, g, R, C, r, c, 0)[:vrow, :vcol].any())
            assert live == bool(mask[r, c]), (r, c, live)
