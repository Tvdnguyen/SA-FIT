"""R31 — a cell drops out of the empirical diff IFF its co-operand is zero.

`verify.py` check #10 excuses every cell that `predict_tile_mask` claims but the
RTL did not corrupt, on the grounds that its co-operand was a structural zero.
That excuse is only worth anything if `cooperand_at` actually names the right
operand. Get an index convention wrong and the check degenerates into "some
number happened to be zero", which would silently bless a genuine routing bug —
the exact failure mode R31 exists to prevent.

So this gate pins the BICONDITIONAL on real RTL, for all nine register classes:

    cell in empirical      ⇒  co-operand != 0
    cell in predicted only ⇒  co-operand == 0

The stimulus deliberately seeds zeros (the production rule forbids them, which
is why V3 can demand exact equality); here we want drops to actually happen, so
the "⇐" direction is exercised rather than vacuous. A run in which no cell ever
drops is itself a failure — it would mean the test proved nothing.

`partial_sum` is different in kind: the corruption is additive, so no operand
gates it. `cooperand_at` returns None and the gate requires that psum cells
never drop at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from phase1.fault_mapping import Register, TileDims, predict_tile_mask
from phase1.fault_mapping.cooperand import CooperandUndefined, cooperand_at
from phase1.fault_mapping.empirical import empirical_tile_mask, random_nonzero_int8

PE_ROWS = PE_COLS = TILE = 4
# Two seeds, but the FULL PE sweep below: an index mix-up in cooperand.py
# (pe_r for pe_c, or the wrong operand matrix) hides at PE(0,0) and shows up
# off-diagonal, so PE coverage buys more than seed count here.
SEEDS = (0, 1)
DATAFLOWS = ("WS", "IS", "OS")
REGISTERS = (Register.INPUT, Register.WEIGHT, Register.PSUM)

# Fraction of operand entries forced to zero. High enough that drops are common
# at 4x4, low enough that most cells still light up.
ZERO_FRACTION = 0.35


def _tile() -> TileDims:
    return TileDims(pe_rows=PE_ROWS, pe_cols=PE_COLS,
                    m_tile=TILE, n_tile=TILE, k_tile=TILE)


def _shapes(dataflow: str, t: TileDims):
    """(A_sub, B_sub) shapes, matching golden_cache.tile_for_pass_*."""
    if dataflow == "WS":
        return (t.m_tile, t.pe_rows), (t.pe_rows, t.pe_cols)
    if dataflow == "IS":
        return (t.pe_rows, t.pe_cols), (t.pe_cols, t.n_tile)
    return (t.pe_rows, t.k_tile), (t.k_tile, t.pe_cols)


def _stimulus_with_zeros(dataflow: str, t: TileDims, seed: int):
    rng = np.random.default_rng(seed)
    a_shape, b_shape = _shapes(dataflow, t)
    A = random_nonzero_int8(a_shape, rng)
    B = random_nonzero_int8(b_shape, rng)
    A[rng.random(a_shape) < ZERO_FRACTION] = 0
    B[rng.random(b_shape) < ZERO_FRACTION] = 0
    return A, B


def _last_cycle(dataflow: str, t: TileDims) -> int:
    span = {"WS": t.m_tile, "IS": t.n_tile}.get(dataflow, t.k_tile)
    return span + t.pe_rows + t.pe_cols - 1


@pytest.mark.parametrize("dataflow", DATAFLOWS)
@pytest.mark.parametrize("register", REGISTERS,
                         ids=[r.name.lower() for r in REGISTERS])
@pytest.mark.parametrize("seed", SEEDS)
def test_r31_drop_iff_zero_cooperand(tmp_path, dataflow, register, seed):
    t = _tile()
    A, B = _stimulus_with_zeros(dataflow, t, seed)
    last = _last_cycle(dataflow, t)

    n_dropped = 0
    n_kept = 0

    for pe_r in range(t.pe_rows):
        for pe_c in range(t.pe_cols):
            for cycle in range(1, last + 2):
                predicted = predict_tile_mask(
                    dataflow, pe_r, pe_c, register, cycle, t)
                if not predicted:
                    continue
                empirical = empirical_tile_mask(
                    dataflow, pe_r, pe_c, register, cycle, t,
                    A=A, B=B,
                    work_dir=tmp_path / f"{pe_r}{pe_c}_c{cycle}",
                )
                where = (f"{dataflow} PE({pe_r},{pe_c}) {register.name} "
                         f"cycle={cycle} seed={seed}")

                assert empirical <= predicted, (
                    f"{where}: empirical escapes predicted "
                    f"{sorted(empirical - predicted)} — routing bug, not a "
                    f"zero-masking question."
                )

                for cell in sorted(predicted - empirical):
                    co = cooperand_at(dataflow, pe_r, pe_c, register, cycle,
                                      t, cell, A, B)
                    assert co is not None, (
                        f"{where}: cell {cell} dropped on a partial_sum strike. "
                        f"Accumulator corruption is additive — nothing can mask "
                        f"it. This falsifies the bit-independence lemma."
                    )
                    assert co == 0, (
                        f"{where}: cell {cell} is missing from the empirical "
                        f"diff but its co-operand is {co} != 0. An XOR flip "
                        f"against a non-zero factor cannot produce a zero "
                        f"product difference, so either the RTL lost a "
                        f"corruption or cooperand_at names the wrong operand."
                    )
                    n_dropped += 1

                for cell in sorted(empirical):
                    n_kept += 1
                    co = cooperand_at(dataflow, pe_r, pe_c, register, cycle,
                                      t, cell, A, B)
                    if co is None:
                        continue          # psum: additive, no operand gates it
                    assert co != 0, (
                        f"{where}: cell {cell} IS corrupted yet cooperand_at "
                        f"reports a zero co-operand. The index convention in "
                        f"cooperand.py disagrees with routing.py / the RTL, "
                        f"which would let check #10 excuse real drops."
                    )

    assert n_kept > 0, f"{dataflow}/{register.name}: no cell was ever corrupted"
    if register != Register.PSUM:
        assert n_dropped > 0, (
            f"{dataflow}/{register.name}: no cell ever dropped, so the "
            f"'drop ⇒ zero' direction was never exercised. Raise "
            f"ZERO_FRACTION or the test is vacuous."
        )


@pytest.mark.parametrize("dataflow", DATAFLOWS)
def test_r31_unreachable_cell_raises(dataflow):
    """Asking for a cell the strike cannot reach must raise, not return 0.

    Returning a default would make an unpredicted drop look excusable.
    """
    t = _tile()
    A, B = _stimulus_with_zeros(dataflow, t, seed=0)
    register = Register.WEIGHT if dataflow != "IS" else Register.INPUT
    cycle = 2
    predicted = predict_tile_mask(dataflow, 0, 0, register, cycle, t)
    assert predicted, "fixture picked a strike with empty support"
    off = (t.pe_rows + 5, t.pe_cols + 5)
    assert off not in predicted
    with pytest.raises(CooperandUndefined):
        cooperand_at(dataflow, 0, 0, register, cycle, t, off, A, B)
