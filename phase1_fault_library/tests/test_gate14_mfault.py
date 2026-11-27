"""Gate 14: the single-event multi-register injector against the existing RTL.

Three properties, per dataflow, on a 4x4 array with several stimulus seeds:

1. No event: the multi-register array reproduces the golden output of the
   single-fault array run with injection disabled, bit-exact.
2. One MSB mask on one register: it reproduces the single-fault array
   (``sa_<df>_faulty.v``) for every PE, register and compute cycle, bit-exact.
3. Two strikes whose corrupted cells cannot meet (accumulator masks in
   different output columns of WS, different output rows of IS, different PEs
   of OS): the output deviation is the sum of the two single-strike deviations.

The interaction of strikes that can meet in one multiplier is measured, not
asserted, by ``mfault_superposition.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phase1.fault_mapping import TileDims, random_nonzero_int8
from phase1.fault_mapping.empirical import _DATAFLOWS, _run_one, _stimulus_shapes
from phase1.fault_mapping.mfault import Event, Strike, run_event

PE = 4
TILE = 4
SEEDS = (0, 1, 2, 3, 4)
LAST_CYCLE = TILE + 2 * PE + 2

def _tile() -> TileDims:
    return TileDims(pe_rows=PE, pe_cols=PE, m_tile=TILE, n_tile=TILE, k_tile=TILE)


def _stimulus(df: str, seed: int):
    rng = np.random.default_rng(seed)
    a_shape, b_shape = _stimulus_shapes(df, _tile())
    return random_nonzero_int8(a_shape, rng), random_nonzero_int8(b_shape, rng)


@pytest.fixture(scope="module")
def wd(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("gate14")


def _first_diff(a: np.ndarray, b: np.ndarray) -> str:
    idx = np.argwhere(a != b)
    if idx.size == 0:
        return "equal"
    i, j = idx[0]
    return f"first divergence at ({i},{j}): {a[i, j]} vs {b[i, j]}; {len(idx)} cells differ"


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("seed", SEEDS)
def test_no_event_is_golden(df, seed, wd):
    A, B = _stimulus(df, seed)
    gold = _run_one(df, _tile(), A, B, wd / f"g_{df}_{seed}", inject_plusargs=("+INJECT_EN=0",))
    mf = run_event(df, _tile(), A, B, wd / f"m_{df}_{seed}", None)
    assert np.array_equal(gold, mf), _first_diff(gold, mf)


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
def test_single_msb_matches_faulty_rtl(df, wd):
    A, B = _stimulus(df, 7)
    tile = _tile()
    checked = 0
    for reg, (key, msb) in enumerate((("m0", 0x80), ("m1", 0x80), ("m2", 0x80000000))):
        for r in range(PE):
            for c in range(PE):
                for cyc in range(2, LAST_CYCLE + 1):
                    ref = _run_one(df, tile, A, B, wd / f"f_{df}", inject_plusargs=(
                        "+INJECT_EN=1", f"+INJECT_CYCLE={cyc}",
                        f"+INJECT_PE_R={r}", f"+INJECT_PE_C={c}", f"+INJECT_REG={reg}"))
                    ev = Event(cycle=cyc, strikes=(Strike(pe_r=r, pe_c=c, **{key: msb}),))
                    got = run_event(df, tile, A, B, wd / f"mf_{df}", ev)
                    assert np.array_equal(ref, got), (
                        f"{df} reg={reg} pe=({r},{c}) cycle={cyc}: " + _first_diff(ref, got))
                    checked += 1
    assert checked == 3 * PE * PE * (LAST_CYCLE - 1)


def _disjoint_psum_pairs(df: str):
    """Pairs of accumulator strikes whose cells lie in different output lines."""
    if df == "WS":
        return [((0, 0), (1, 2)), ((2, 1), (3, 3)), ((1, 0), (0, 3))]
    if df == "IS":
        return [((0, 0), (2, 1)), ((1, 2), (3, 0)), ((3, 3), (0, 1))]
    return [((0, 0), (1, 1)), ((2, 3), (3, 0)), ((1, 2), (2, 2))]


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("seed", SEEDS)
def test_disjoint_accumulator_strikes_add(df, seed, wd):
    A, B = _stimulus(df, seed)
    tile = _tile()
    rng = np.random.default_rng(100 + seed)
    gold = run_event(df, tile, A, B, wd / f"d_{df}", None)
    for (pa, pb) in _disjoint_psum_pairs(df):
        cyc = int(rng.integers(3, LAST_CYCLE - 2))
        ma, mb = (1 << int(rng.integers(0, 31))), (1 << int(rng.integers(0, 31)))
        sa = Strike(pe_r=pa[0], pe_c=pa[1], m2=ma)
        sb = Strike(pe_r=pb[0], pe_c=pb[1], m2=mb)
        da = run_event(df, tile, A, B, wd / f"d_{df}", Event(cyc, (sa,))).astype(np.int64) - gold
        db = run_event(df, tile, A, B, wd / f"d_{df}", Event(cyc, (sb,))).astype(np.int64) - gold
        dab = run_event(df, tile, A, B, wd / f"d_{df}", Event(cyc, (sa, sb))).astype(np.int64) - gold
        assert np.array_equal(dab, da + db), f"{df} {pa}+{pb} cycle={cyc}: " + _first_diff(dab, da + db)
