"""Events: every pass of a layer, placed on its cells, adds up to the layer's GEMM.

``events.Layer`` slices the image's im2col matrix into the passes of the phase-1
plugins, runs each pass golden through ``sasim`` and places the output tile on the
layer's cells (``n*M + m``). The sum over passes must be the integer GEMM of the
layer, which checks the slicing, the pass order, the tile offsets and the cell
map together. Each test names the wrong implementation it catches.
"""

from __future__ import annotations

import math
import types

import numpy as np
import pytest

from phase2.seuline.events import Layer, _merge, _strikes_of_pair, sample_events


def _pm(df, M, K, N, R, C):
    from phase1.algorithm2.pass_resolver import PassMap

    meta = {"gemm_M": M, "gemm_K": K, "gemm_N": N}
    if df == "WS":
        n_pass = math.ceil(M / min(M, 64)) * math.ceil(K / R) * math.ceil(N / C)
    elif df == "IS":
        n_pass = math.ceil(N / min(N, 64)) * math.ceil(M / R) * math.ceil(K / C)
    else:
        n_pass = math.ceil(K / min(K, 64)) * math.ceil(M / R) * math.ceil(N / C)
    return PassMap.from_tmap_meta({**meta, "pass_cycle_counts": [10] * n_pass}, df, R, C)


def _conv(rng, C_in=3, C_out=5, H=7, k=3, pad=1, stride=1):
    xq = rng.integers(-128, 128, size=(2, C_in, H, H))
    xq[rng.random(xq.shape) < 0.3] = 0
    wq = rng.integers(-128, 128, size=(C_out, C_in * k * k))
    ld = types.SimpleNamespace(xq=xq, wq=wq, geom=(C_in, k, k, stride, stride, pad, pad, 1, 1))
    Ho = (H + 2 * pad - k) // stride + 1
    return ld, Ho * Ho, C_in * k * k, C_out


def _linear(rng, n_in=37, n_out=11):
    xq = rng.integers(-128, 128, size=(2, n_in))
    wq = rng.integers(-128, 128, size=(n_out, n_in))
    return types.SimpleNamespace(xq=xq, wq=wq, geom=None), 1, n_in, n_out


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("kind", ["conv", "conv_s2", "linear"])
@pytest.mark.parametrize("R,C", [(4, 4), (8, 8)])
def test_passes_add_up_to_the_gemm(df, kind, R, C):
    # Wrong: a tile offset on the wrong axis, a pass index unpacked in another loop
    # order, cells laid out (m, n) instead of (n, m), or a padded row placed on a cell.
    rng = np.random.default_rng([R, ord(df[0]), len(kind)])
    if kind == "linear":
        ld, M, K, N = _linear(rng)
    else:
        ld, M, K, N = _conv(rng, stride=2 if kind == "conv_s2" else 1)
    pm = _pm(df, M, K, N, R, C)
    lay = Layer(ld, pm, R, C, df)
    for img in (0, 1):
        out = np.zeros(N * M, np.int64)
        for p in range(pm.n_passes):
            _a, _b, g, off, MM = lay.tile(img, p)
            cells, d = lay.cells(g, off, MM)
            np.add.at(out, cells, d.astype(np.int64))
        ref = (lay.A(img) @ lay.B).T.ravel()
        assert np.array_equal(out, ref)


def test_pairs_become_one_strike_per_pe():
    # Wrong: two flip-flops of one PE sent as two strikes (the RTL takes one mask per register).
    sa, sb = _strikes_of_pair([1, 2, 0, 3, 1, 2, 2, 17])
    assert len(_merge(sa, sb)) == 1 and _merge(sa, sb)[0].m0 == 8 and _merge(sa, sb)[0].m2 == 1 << 17
    sa, sb = _strikes_of_pair([1, 2, 0, 3, 1, 3, 1, 5])
    assert len(_merge(sa, sb)) == 2


def test_live_member_follows_the_library_rule():
    # Wrong: a held register counted live only at its active edges, or live past the end of its pass.
    from phase1.algorithm2.pass_resolver import PassMap

    from phase2.seuline.events import live_member

    pm = PassMap.from_tmap_meta({"gemm_M": 4, "gemm_K": 8, "gemm_N": 4, "pass_cycle_counts": [10, 10]},
                                "WS", 4, 4)
    tm = types.SimpleNamespace(active={(1, 1): [4, 6, 15]})
    # pass 0 covers global cycles 1..10, pass 1 11..20; local edge e is global e + 1 in pass 0
    assert live_member(tm, pm, 1, 1, 0, 0, 3)          # streaming, global 4 is active
    assert not live_member(tm, pm, 1, 1, 0, 0, 4)      # streaming, global 5 is not
    assert live_member(tm, pm, 1, 1, 1, 0, 4)          # held, an active edge (6) follows in the pass
    assert not live_member(tm, pm, 1, 1, 1, 0, 6)      # held, the next active edge (15) is in pass 1
    assert live_member(tm, pm, 1, 1, 1, 1, 2)          # held, pass 1 local 2 is global 13 <= 15


def test_sampling_is_reproducible_and_block_free():
    # Wrong: events that depend on how many blocks the layer is split into.
    from phase1.algorithm2.pass_resolver import PassMap

    tm = types.SimpleNamespace(active={(0, 0): [3, 4, 5], (1, 2): [4, 9]})
    pm = PassMap.from_tmap_meta({"gemm_M": 8, "gemm_K": 4, "gemm_N": 4, "pass_cycle_counts": [12]}, "WS", 4, 4)
    a = sample_events("semt", 50, 1, tm, pm, 4, 4)
    b = sample_events("semt", 50, 1, tm, pm, 4, 4)
    assert a == b and all(e["pe"] in [(0, 0), (1, 2)] for e in a)
