"""Gate S: the cycle-accurate pass model equals the RTL injector, bit-exact.

``phase2.seuline.sasim.simulate`` must give (1) the integer GEMM of the tile
without an event, and (2) exactly the output tile of
``phase1.fault_mapping.mfault.run_event`` (iverilog on ``sa_<df>_mfault.v``) for
random single-event multi-register upsets: one to three struck PEs at one compute
edge, chosen on the same PE, the right and the lower neighbour so that the three
interaction classes of the RTL (an operand meeting a corrupted operand in the next
PE's multiplier, and an accumulator flip on a MAC already changed by an operand)
occur, with XOR masks on every register, transients on the operand wires, and 40 %
zero operands. Each test names the wrong implementation it catches.
"""

from __future__ import annotations

import numpy as np
import pytest

from phase2.seuline.sasim import Event, Strike, simulate, wrap32

PE_SIZES = [(4, 4), (8, 8)]
TILE = 8
N_EVENTS = 40


def _tile_dims(R, C):
    from phase1.fault_mapping import TileDims

    return TileDims(pe_rows=R, pe_cols=C, m_tile=TILE, n_tile=TILE, k_tile=TILE)


def _stimulus(df, R, C, rng):
    from phase1.fault_mapping.empirical import _stimulus_shapes

    a_shape, b_shape = _stimulus_shapes(df, _tile_dims(R, C))
    A = rng.integers(-128, 128, size=a_shape)
    B = rng.integers(-128, 128, size=b_shape)
    A[rng.random(a_shape) < 0.4] = 0
    B[rng.random(b_shape) < 0.2] = 0
    return A.astype(np.int64), B.astype(np.int64)


def _random_event(df, R, C, rng):
    cycle = int(rng.integers(2, TILE + R + C))
    r, c = int(rng.integers(0, R)), int(rng.integers(0, C))
    pes = [(r, c)]
    for dr, dc in ((0, 1), (1, 0), (0, 0)):
        if rng.random() < 0.5 and r + dr < R and c + dc < C:
            pes.append((r + dr, c + dc))
    strikes = []
    for (pr, pc) in pes:
        def mask(bits):
            if rng.random() < 0.5:
                return 0
            m = 0
            for _ in range(int(rng.integers(1, 4))):
                m |= 1 << int(rng.integers(0, bits))
            return m
        wire = None
        if rng.random() < 0.3:
            wire = 1 if df == "IS" else (int(rng.integers(0, 2)) if df == "OS" else 0)
        strikes.append(Strike(pr, pc, m0=mask(8), m1=mask(8), m2=mask(32), wire=wire,
                              value=int(rng.integers(-128, 128))))
    return Event(cycle, tuple(strikes))


def _gemm(df, A, B):
    return wrap32(A @ B)


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("R,C", PE_SIZES)
def test_golden_is_the_gemm(df, R, C):
    # Wrong: a skew off by one cycle, or an output captured at the wrong edge.
    rng = np.random.default_rng([R, C, ord(df[0])])
    for _ in range(5):
        A, B = _stimulus(df, R, C, rng)
        got = simulate(df, A, B, R, C)
        assert np.array_equal(got, _gemm(df, A, B))


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("R,C", PE_SIZES)
def test_events_match_rtl(df, R, C, tmp_path):
    # Wrong: a held operand flipped after the multiply, an accumulator flip applied to the
    # clean MAC, a transient not forwarded, or a forwarded value that misses the next PE.
    from phase1.fault_mapping import mfault

    rng = np.random.default_rng([R, C, ord(df[0]), 7])
    tile = _tile_dims(R, C)
    bad = []
    for i in range(N_EVENTS):
        A, B = _stimulus(df, R, C, rng)
        ev = _random_event(df, R, C, rng)
        rtl_ev = mfault.Event(ev.cycle, tuple(mfault.Strike(s.pe_r, s.pe_c, s.m0, s.m1, s.m2, s.wire, s.value)
                                             for s in ev.strikes))
        rtl = np.asarray(mfault.run_event(df, tile, A.astype(np.int8), B.astype(np.int8),
                                          tmp_path / f"e{i}", rtl_ev), np.int64)
        got = simulate(df, A, B, R, C, ev)
        if not np.array_equal(got, rtl):
            idx = np.argwhere(got != rtl)[0]
            bad.append((i, ev, tuple(idx), int(got[tuple(idx)]), int(rtl[tuple(idx)])))
    assert not bad, f"{len(bad)} of {N_EVENTS} events differ; first: {bad[0]}"
