"""rtlsfi on the RTL: the load / clear-cycle flips and the outer draw.

Runs iverilog on 4x4 tiles. Each test names the wrong implementation it catches.
"""

from __future__ import annotations

import numpy as np
import pytest

from phase2.seuline.rtlsfi import HELD, WIDTH, Rtl, draw_outer

R, C, T = 4, 4, 5


def _ops(df, rng):
    from phase1.fault_mapping import TileDims
    from phase1.fault_mapping.empirical import _stimulus_shapes

    sa, sb = _stimulus_shapes(df, TileDims(pe_rows=R, pe_cols=C, m_tile=T, n_tile=T, k_tile=T))
    a = rng.integers(1, 128, sa) * rng.choice([-1, 1], sa)
    b = rng.integers(1, 128, sb) * rng.choice([-1, 1], sb)
    return a.astype(np.int64), b.astype(np.int64)


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
def test_load_clear_flip_equals_edge0_flip_on_rtl(df, tmp_path):
    # Wrong: the stationary operand flipped at the wrong index or in the wrong matrix, the OS start value
    # taken as the clean MAC, or the flip sent through the injector at cycle 1 (where the RTL drops it).
    from phase1.fault_mapping import mfault

    rng = np.random.default_rng(ord(df[0]))
    rtl = Rtl(df, R, C, tmp_path)
    a, b = _ops(df, rng)
    g = rtl.run(a, b)
    reg = HELD[df]
    bad = []
    for r, c in ((0, 1), (1, 0), (2, 3), (3, 3)):
        for bit in (0, 3, WIDTH[reg] - 1):
            f, method = rtl.flip(a, b, g, 1, reg, r, c, bit)
            m = [0, 0, 0]
            m[reg] = 1 << bit
            want = rtl.run(a, b, mfault.Event(2, (mfault.Strike(r, c, m0=m[0], m1=m[1], m2=m[2]),)))
            if not np.array_equal(f, want) or np.array_equal(f, g):
                bad.append((r, c, bit, method))
    assert not bad, bad


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
def test_reset_cycle_and_unheld_load_cycle_change_nothing(df, tmp_path):
    # Wrong: a flip at the reset edge, or of a register the load / clear edge rewrites, counted as live.
    rng = np.random.default_rng(7)
    rtl = Rtl(df, R, C, tmp_path)
    a, b = _ops(df, rng)
    g = rtl.run(a, b)
    for reg in range(3):
        f, method = rtl.flip(a, b, g, 0, reg, 1, 2, 2)
        assert method == 0 and np.array_equal(f, g)
        if reg != HELD[df]:
            f, method = rtl.flip(a, b, g, 1, reg, 1, 2, 2)
            assert method == 0 and np.array_equal(f, g)


def test_os_origin_accumulator_in_clear_cycle(tmp_path):
    # Wrong: the accumulation not wrapped at bit 31, or the change placed off PE(0,0)'s output.
    rng = np.random.default_rng(3)
    rtl = Rtl("OS", R, C, tmp_path)
    a, b = _ops("OS", rng)
    g = rtl.run(a, b)
    for bit in (0, 17, 31):
        f, method = rtl.flip(a, b, g, 1, 2, 0, 0, bit)
        d = f - g
        assert method == 3 and np.count_nonzero(d) == 1
        assert (int(g[0, 0]) + (1 << bit) - int(f[0, 0])) % (1 << 32) == 0


def test_outer_draw_uniform_over_cycles():
    # Wrong: passes drawn uniformly instead of by their cycles, a cycle outside the pass, or a bit past the
    # register's width.
    S = draw_outer(60000, 1, [10, 30], R, C, 3)
    share = (S["p"] == 1).mean()
    assert abs(share - 0.75) < 0.01
    assert (S["t"] < np.array([10, 30])[S["p"]]).all() and (S["t"] >= 0).all()
    assert (S["bits"] < np.array(WIDTH)[S["reg"]][:, None]).all()
    assert abs((S["t"][S["p"] == 1] == 1).mean() - 1 / 30) < 0.005


def test_layer_change_wraps_the_cell_sum():
    # Wrong: the pass's change added to the cell's sum without the INT32 wrap of the K-pass accumulation (an
    # accumulator bit-31 flip whose pass partial differs in sign from the cell sum lands on the other rail).
    from phase2.seuline.rtlsfi import layer_change

    S = np.array([-500, 500, -500, 7])
    d = np.array([-(1 << 31), -(1 << 31), 1 << 30, 3], np.float64)
    eff = layer_change(S, d)
    assert eff.tolist() == [1 << 31, -(1 << 31), 1 << 30, 3]
    wrapped = S + eff
    assert ((wrapped >= -(1 << 31)) & (wrapped < (1 << 31))).all()
