"""Full population: the predicted change of every single-bit upset equals the replayed one.

``fullpop.judge_sample`` predicts an operand flip as ``(v' - v) * U`` from the bit-0
response and an accumulator flip as ``(X ^ 2^b) - X`` on the one output cell of that
partial sum, with ``v`` and ``X`` read from the golden trace. Both must equal
``sasim`` replaying the flip itself (bit-exact with the RTL, Gate S), placed on the
layer cells. The schedule-based liveness must call the WS last-column forwarding
register and a partial sum before its output's first MAC dead. Each test names the
wrong implementation it catches.
"""

from __future__ import annotations

import numpy as np
import pytest

from phase2.seuline.events import Layer
from phase2.seuline.fullpop import Golden, _strike, judge_sample
from phase2.seuline.sasim import Event, simulate

from .test_events import _conv, _pm


def _setup(df, R, C, seed):
    rng = np.random.default_rng([seed, R, ord(df[0])])
    ld, M, K, N = _conv(rng, C_in=4, C_out=6, H=7)
    pm = _pm(df, M, K, N, R, C)
    lay = Layer(ld, pm, R, C, df)
    return rng, lay, pm


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("R,C", [(4, 4), (8, 8)])
def test_predicted_flips_equal_replayed_flips(df, R, C):
    # Wrong: the trace read one edge late, the sign taken from the clean operand instead
    # of the latched value, the accumulator change put on another output, or U scaled wrong.
    rng, lay, pm = _setup(df, R, C, 1)
    gold = Golden(lay)
    n_edges = {"WS": pm.m_chunk_size, "IS": pm.n_chunk_size, "OS": pm.k_chunk_size}[df] + R + C - 2
    checked = 0
    for _ in range(60):
        p = int(rng.integers(0, pm.n_passes))
        k, r, c, reg = (int(rng.integers(0, n_edges)), int(rng.integers(0, R)), int(rng.integers(0, C)),
                        int(rng.integers(0, 3)))
        img = int(rng.integers(0, 2))
        pts, meta = judge_sample(lay, gold, img, p, k, r, c, reg)
        assert meta["linear"]
        a, b, g, off, M = lay.tile(img, p)
        for kind, bit, _sign, cells, dv in pts:
            if kind != 0:
                continue
            d = simulate(df, a, b, R, C, Event(k + 2, (_strike(reg, r, c, 1 << bit),))) - g
            ref_c, ref_v = lay.cells(d, off, M)
            o1, o2 = np.argsort(cells), np.argsort(ref_c)
            assert np.array_equal(cells[o1], ref_c[o2]) and np.array_equal(dv[o1], ref_v[o2]), (p, k, r, c, reg, bit)
            checked += 1
    assert checked > 100


def test_schedule_liveness_dead_slots():
    # Wrong: liveness that counts the pruned last-column forwarding register or a partial
    # sum before its output's first MAC.
    _rng, lay, pm = _setup("WS", 4, 4, 2)
    gold = Golden(lay)
    _pts, meta = judge_sample(lay, gold, 0, 0, 5, 1, 3, 0)    # WS a_reg in the last column
    assert not meta["ace"]
    pts, meta = judge_sample(lay, gold, 0, 0, 0, 3, 3, 2)     # WS psum of PE(3,3) at edge 0: m = -6
    assert not meta["ace"] and not pts
    _pts, meta = judge_sample(lay, gold, 0, 0, 6, 3, 3, 2)    # same PE, m = 0
    assert meta["ace"]
