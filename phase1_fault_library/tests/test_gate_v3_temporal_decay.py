"""V3 — temporal decay of the held-operand support (SEU-INJ-SPEC-2.1 §VI.1).

The streaming classes have a SPATIAL invariant that Gate 11 already pins: the
group length is bounded by the PE's downstream fan-out, so it decays with the
PE's *position*. The two held classes get a new, orthogonal invariant: their
support is the set of MACs remaining in the tile, so it decays with the *strike
cycle*, one cell per cycle:

    WS weight:  |support| = MT - m_tau,   m_tau = tau - 2 - pe_r - pe_c
    IS input:   |support| = NT - j_tau,   j_tau = tau - 2 - pe_r - pe_c

clamped so a strike before the PE's first MAC gives the full column/row, and
empty once the strike is past the last MAC.

This gate sweeps tau across each PE's whole compute window, on real RTL, and
requires the empirical diff to match that law exactly (up to the structural
zero-padding subset allowed by Gate-12 semantics). An off-by-one here means the
RTL and routing.py disagree about D1, which is precisely the class of bug that
made every Linear weight fault unobservable under the old model.
"""

from __future__ import annotations

import pytest

import numpy as np

from phase1.fault_mapping import Register, TileDims, predict_tile_mask
from phase1.fault_mapping.empirical import empirical_tile_mask, random_nonzero_int8

HELD = [("WS", Register.WEIGHT), ("IS", Register.INPUT)]
SEEDS = (0, 1, 2, 3, 4)
PE_ROWS = PE_COLS = TILE_SIZE = 4

# Helpers are duplicated from test_gate11_analytical_vs_rtl rather than imported:
# tests/ has no __init__.py, so a cross-module import would depend on pytest's
# import mode.


def _tile_for(_dataflow: str) -> TileDims:
    return TileDims(pe_rows=PE_ROWS, pe_cols=PE_COLS, m_tile=TILE_SIZE,
                    n_tile=TILE_SIZE, k_tile=TILE_SIZE)


def _last_cycle_for(dataflow: str, tile: TileDims) -> int:
    span = {"WS": tile.m_tile, "IS": tile.n_tile}.get(dataflow, tile.k_tile)
    return span + tile.pe_rows + tile.pe_cols - 1


def _stimulus_for(dataflow: str, tile: TileDims, seed: int):
    rng = np.random.default_rng(seed)
    if dataflow == "WS":
        return (random_nonzero_int8((tile.m_tile, tile.pe_rows), rng),
                random_nonzero_int8((tile.pe_rows, tile.pe_cols), rng))
    return (random_nonzero_int8((tile.pe_rows, tile.pe_cols), rng),
            random_nonzero_int8((tile.pe_cols, tile.n_tile), rng))


def _expected_len(dataflow: str, pe_r: int, pe_c: int, cycle: int, tile) -> int:
    """The decay law, including both boundaries.

    Cycle 1 is the w_load / in_load posedge. That write is the restoring
    independent source and stays unmasked (R15/R16), so a strike scheduled there
    stores nothing and the support is EMPTY -- it is NOT the "before the first
    MAC" case, which lives at cycles >= 2 and does give the full column/row.
    """
    if cycle < 2:
        return 0
    span = tile.m_tile if dataflow == "WS" else tile.n_tile
    start = cycle - 2 - pe_r - pe_c
    if start >= span:
        return 0
    return span - max(0, start)


@pytest.mark.parametrize("dataflow,register", HELD, ids=["WS-weight", "IS-input"])
@pytest.mark.parametrize("seed", SEEDS)
def test_v3_predicted_support_decays_one_cell_per_cycle(dataflow, register, seed):
    """The analytical law, on the corner PEs and one interior PE."""
    tile = _tile_for(dataflow)
    last = _last_cycle_for(dataflow, tile)
    corners = [(0, 0), (0, tile.pe_cols - 1), (tile.pe_rows - 1, 0),
               (tile.pe_rows - 1, tile.pe_cols - 1), (1, 2)]
    for pe_r, pe_c in corners:
        sizes = []
        for cycle in range(1, last + 2):
            mask = predict_tile_mask(dataflow, pe_r, pe_c, register, cycle, tile)
            assert len(mask) == _expected_len(dataflow, pe_r, pe_c, cycle, tile), (
                f"{dataflow} PE({pe_r},{pe_c}) {register.name} cycle={cycle}: "
                f"|support|={len(mask)}, law says "
                f"{_expected_len(dataflow, pe_r, pe_c, cycle, tile)}"
            )
            sizes.append(len(mask))
        # From the first compute cycle on, the support is monotone
        # non-increasing (sizes[0] is the load posedge and is excluded).
        for a, b in zip(sizes[1:], sizes[2:]):
            assert b <= a, (
                f"{dataflow} PE({pe_r},{pe_c}): support grew with the strike "
                f"cycle ({a} -> {b}) — the decay direction is inverted."
            )
        assert sizes[0] == 0, "the load posedge must store no flip"
        assert sizes[1] == (tile.m_tile if dataflow == "WS" else tile.n_tile), (
            "a strike at the first compute cycle must corrupt the whole tile "
            "column/row"
        )
        assert sizes[-1] == 0


@pytest.mark.parametrize("dataflow,register", HELD, ids=["WS-weight", "IS-input"])
@pytest.mark.parametrize("seed", SEEDS)
def test_v3_rtl_matches_the_decay_law(tmp_path, dataflow, register, seed):
    """Same sweep against the real faulty SA, not just the formula.

    Gate-12 semantics: empirical is a SUBSET of predicted (a MAC whose
    co-operand is a structural zero contributes nothing). With the non-zero
    stimulus rule the two coincide, so a strict subset that is also SMALLER than
    predicted is reported rather than silently accepted.
    """
    tile = _tile_for(dataflow)
    last = _last_cycle_for(dataflow, tile)
    A, B = _stimulus_for(dataflow, tile, seed=seed)

    for pe_r, pe_c in [(0, 0), (1, 1), (tile.pe_rows - 1, tile.pe_cols - 1)]:
        for cycle in range(1, last + 2):
            predicted = predict_tile_mask(
                dataflow, pe_r, pe_c, register, cycle, tile)
            empirical = empirical_tile_mask(
                dataflow, pe_r, pe_c, register, cycle, tile,
                A=A, B=B,
                work_dir=tmp_path / f"{dataflow}_{pe_r}{pe_c}_c{cycle}",
            )
            assert empirical <= predicted, (
                f"{dataflow} PE({pe_r},{pe_c}) {register.name} cycle={cycle}: "
                f"empirical has cells outside predicted "
                f"{sorted(empirical - predicted)} — routing.py and the RTL "
                "disagree (a D1 variant mismatch shows up here first)."
            )
            assert empirical == predicted, (
                f"{dataflow} PE({pe_r},{pe_c}) {register.name} cycle={cycle}: "
                f"empirical is a STRICT subset ({len(empirical)} of "
                f"{len(predicted)} cells). With non-zero stimulus every "
                f"remaining MAC must light up; missing "
                f"{sorted(predicted - empirical)}"
            )
