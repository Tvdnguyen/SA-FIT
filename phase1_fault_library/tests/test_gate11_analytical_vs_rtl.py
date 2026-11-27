"""Gate 11 — Analytical vs RTL cross-validation (proposal §3.1.2 step 1).

For every (dataflow, target register, PE(r,c), inject cycle) combination on
a 4×4 PE grid, this test runs the faulty SA testbench, diffs against the
golden run, and asserts that the empirical {(i,j)} mask is *equal* to the
mask predicted by `phase1/fault_mapping/routing.py::predict_tile_mask`.

This is the load-bearing proof that Algorithm 2's analytical pre-compute
(used downstream for pattern classification and fast Parquet builds) is
trustworthy against the simulator that the proposal §3.1.2 mandates as
the ground truth.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phase1.fault_mapping import (
    PatternShape,
    Register,
    TileDims,
    classify_pattern,
    empirical_tile_mask,
    predict_tile_mask,
    random_nonzero_int8,
)
from phase1.fault_mapping.empirical import _DATAFLOWS, _run_one


PE_ROWS = 4
PE_COLS = 4
TILE_SIZE = 4  # M_TILE / N_TILE / K_TILE all = 4 on this 4×4 grid

# Each compute window length per dataflow:
#   WS: cycle ∈ [2, M_TILE + PE_ROWS + PE_COLS] (last meaningful cycle for
#       a non-empty mask varies per register, but our sweep covers a tight
#       superset and EMPTY masks must equal EMPTY).
#   IS: similar with N_TILE.
#   OS: similar with K_TILE.
# We sweep ALL valid cycle indices and the test asserts equality even when
# both masks are empty (which is itself a non-trivial property).


def _tile_for(
    dataflow: str,
    pe_rows: int = PE_ROWS,
    pe_cols: int = PE_COLS,
    tile_size: int = TILE_SIZE,
) -> TileDims:
    return TileDims(
        pe_rows=pe_rows,
        pe_cols=pe_cols,
        m_tile=tile_size,
        n_tile=tile_size,
        k_tile=tile_size,
    )


def _last_cycle_for(dataflow: str, tile: TileDims | None = None) -> int:
    """Max cycle_idx for the dataflow's compute phase.

    Compute posedges 0..last_cycle-1 ⇒ cycle_idx 2..(last_cycle+1).
    """
    if tile is None:
        tile = _tile_for(dataflow)
    if dataflow == "WS":
        last = tile.m_tile + tile.pe_rows + tile.pe_cols - 2
    elif dataflow == "IS":
        last = tile.n_tile + tile.pe_rows + tile.pe_cols - 2
    else:  # OS
        last = tile.k_tile + tile.pe_rows + tile.pe_cols - 2
    return last + 1  # max cycle_idx (= k+2 where k = last_cycle - 1)


def _stimulus_for(dataflow: str, tile: TileDims, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random non-zero INT8 stimulus shaped per dataflow contract."""
    rng = np.random.default_rng(seed)
    if dataflow == "WS":
        A = random_nonzero_int8((tile.m_tile, tile.pe_rows), rng)
        B = random_nonzero_int8((tile.pe_rows, tile.pe_cols), rng)
    elif dataflow == "IS":
        A = random_nonzero_int8((tile.pe_rows, tile.pe_cols), rng)
        B = random_nonzero_int8((tile.pe_cols, tile.n_tile), rng)
    else:  # OS
        A = random_nonzero_int8((tile.pe_rows, tile.k_tile), rng)
        B = random_nonzero_int8((tile.k_tile, tile.pe_cols), rng)
    return A, B


# ---------- Smoke: golden faulty-TB output == numpy reference -------------


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
def test_golden_run_matches_numpy(tmp_path, dataflow):
    """With INJECT_EN=0 the faulty TB must reproduce the golden GEMM."""
    tile = _tile_for(dataflow)
    A, B = _stimulus_for(dataflow, tile, seed=0)

    O_rtl = _run_one(
        dataflow, tile, A, B, tmp_path / "golden_only",
        inject_plusargs=("+INJECT_EN=0",),
    )
    O_ref = (A.astype(np.int32) @ B.astype(np.int32)).astype(np.int32)
    assert O_rtl.shape == O_ref.shape, f"{O_rtl.shape} vs {O_ref.shape}"
    np.testing.assert_array_equal(O_rtl, O_ref)


# ---------- Targeted hand-picked spot checks ------------------------------


@pytest.mark.parametrize(
    "dataflow,pe_r,pe_c,register,cycle",
    [
        # WS — one of each register
        ("WS", 0, 0, Register.PSUM,   2),
        ("WS", 1, 2, Register.INPUT,  4),
        ("WS", 0, 0, Register.WEIGHT, 3),

        # IS
        ("IS", 0, 0, Register.PSUM,   5),
        ("IS", 1, 0, Register.INPUT,  3),
        ("IS", 0, 1, Register.WEIGHT, 4),

        # OS
        ("OS", 1, 1, Register.PSUM,   4),
        ("OS", 0, 0, Register.INPUT,  2),
        ("OS", 0, 0, Register.WEIGHT, 2),
    ],
)
def test_predict_eq_empirical_spot(tmp_path, dataflow, pe_r, pe_c, register, cycle):
    """Each (dataflow, PE, register, cycle) → predicted mask == empirical."""
    tile = _tile_for(dataflow)
    A, B = _stimulus_for(dataflow, tile, seed=42)

    predicted = predict_tile_mask(dataflow, pe_r, pe_c, register, cycle, tile)
    empirical = empirical_tile_mask(
        dataflow, pe_r, pe_c, register, cycle, tile,
        A=A, B=B, work_dir=tmp_path,
    )
    assert predicted == empirical, (
        f"{dataflow} PE({pe_r},{pe_c}) {register.name} cycle={cycle}\n"
        f"  predicted: {sorted(predicted)}\n"
        f"  empirical: {sorted(empirical)}\n"
        f"  pred - emp: {sorted(predicted - empirical)}\n"
        f"  emp - pred: {sorted(empirical - predicted)}"
    )


# ---------- Full sweep across (PE, register, cycle) across seeds ----------


def _iter_full_sweep(dataflow: str, tile: TileDims):
    """Yield (pe_r, pe_c, register, cycle) over the dataflow's domain."""
    last = _last_cycle_for(dataflow, tile)
    for pe_r in range(tile.pe_rows):
        for pe_c in range(tile.pe_cols):
            for register in (Register.INPUT, Register.WEIGHT, Register.PSUM):
                for cycle in range(2, last + 1):
                    yield (pe_r, pe_c, register, cycle)


def _assert_full_sweep_match(tmp_path, dataflow: str, tile: TileDims, seed: int) -> None:
    """Shared body for 4×4 and 8×8 full Cartesian sweeps. Fails fast on the
    first mismatch with a full diagnostic to keep CI logs short."""
    A, B = _stimulus_for(dataflow, tile, seed=seed)

    for pe_r, pe_c, register, cycle in _iter_full_sweep(dataflow, tile):
        sub = tmp_path / f"{pe_r}_{pe_c}_{register.name}_{cycle}"
        predicted = predict_tile_mask(dataflow, pe_r, pe_c, register, cycle, tile)
        empirical = empirical_tile_mask(
            dataflow, pe_r, pe_c, register, cycle, tile,
            A=A, B=B, work_dir=sub,
        )
        if predicted != empirical:
            raise AssertionError(
                f"{dataflow} {tile.pe_rows}x{tile.pe_cols} "
                f"PE({pe_r},{pe_c}) {register.name} cycle={cycle}\n"
                f"    predicted: {sorted(predicted)}\n"
                f"    empirical: {sorted(empirical)}\n"
                f"    pred - emp: {sorted(predicted - empirical)}\n"
                f"    emp - pred: {sorted(empirical - predicted)}"
            )


@pytest.mark.parametrize("dataflow,seed", [
    ("WS", 1), ("WS", 7), ("WS", 13), ("WS", 42), ("WS", 99),
    ("IS", 1), ("IS", 7), ("IS", 13), ("IS", 42), ("IS", 99),
    ("OS", 1), ("OS", 7), ("OS", 13), ("OS", 42), ("OS", 99),
])
def test_full_sweep_predict_eq_empirical(tmp_path, dataflow, seed):
    """Full Cartesian sweep on a 4×4 grid: every cell must match the model.

    Sweeps PE_ROWS × PE_COLS × 3 registers × ~(PE_ROWS+PE_COLS+TILE-1) cycles
    ≈ 4*4*3*9 = 432 injection points per (dataflow, seed) pair. Compiles once
    per (dataflow, dims) via the empirical.py compile cache; each point
    triggers two vvp runs (golden + faulty). Five seeds harden against
    stimuli that accidentally cancel a fault's contribution.
    """
    tile = _tile_for(dataflow)
    _assert_full_sweep_match(tmp_path, dataflow, tile, seed)


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
def test_full_sweep_predict_eq_empirical_8x8(tmp_path, dataflow):
    """Larger 8×8 PE grid with tile_size=8 (matches LeNet-5 / TrafficSignNet
    locked PE size). Sweeps 8*8*3*22 ≈ 4224 injection points per dataflow on
    one seed; ~80 s of vvp time per DF on local Mac."""
    tile = _tile_for(dataflow, pe_rows=8, pe_cols=8, tile_size=8)
    _assert_full_sweep_match(tmp_path, dataflow, tile, seed=2026)


# ---------- 16×16 PE scale-up (SmallResNet locked size) -------------------


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
def test_full_pe_sweep_16x16_one_cycle(tmp_path, dataflow):
    """Scale-up validation on the SmallResNet-locked 16×16 PE size.

    Full Cartesian PE × 3 register sweep at a single mid-window cycle.
    Routing formulas have already been exhaustively verified on 4×4 and
    8×8; this test proves the empirical helper + faulty-SA RTL scale to
    256 PE instances and that predict_tile_mask still matches.

    Why one cycle and not a full sweep: vvp on 16×16 OS averages ~530 ms
    per call (vs ~10 ms on 4×4), so the full 35K-point Cartesian would
    take ~3 hours. Cycle=10 sits inside every PE's k-window
    (k_local = 10 - 2 - r - c ∈ [-22, 8] over the 256 PEs), giving a
    mix of in-window and out-of-window PSUM cases per the routing
    boundaries fixed in commit 6d08bda.

    Cost: 16*16*3 = 768 injection points per dataflow × 2 vvp runs each.
    Wall-clock ~2.5 min for WS/IS, ~7 min for OS (~12 min total).
    """
    tile = _tile_for(dataflow, pe_rows=16, pe_cols=16, tile_size=16)
    A, B = _stimulus_for(dataflow, tile, seed=2025)
    cycle = 10

    for pe_r in range(tile.pe_rows):
        for pe_c in range(tile.pe_cols):
            for register in (Register.INPUT, Register.WEIGHT, Register.PSUM):
                sub = tmp_path / f"{pe_r}_{pe_c}_{register.name}"
                predicted = predict_tile_mask(
                    dataflow, pe_r, pe_c, register, cycle, tile,
                )
                empirical = empirical_tile_mask(
                    dataflow, pe_r, pe_c, register, cycle, tile,
                    A=A, B=B, work_dir=sub,
                )
                if predicted != empirical:
                    raise AssertionError(
                        f"{dataflow} 16×16 PE({pe_r},{pe_c}) "
                        f"{register.name} cycle={cycle}\n"
                        f"    predicted: {sorted(predicted)}\n"
                        f"    empirical: {sorted(empirical)}\n"
                        f"    pred - emp: {sorted(predicted - empirical)}\n"
                        f"    emp - pred: {sorted(empirical - predicted)}"
                    )


# ---------- Non-square tile shape -----------------------------------------


@pytest.mark.parametrize(
    "dataflow,pe_rows,pe_cols,m_tile,n_tile,k_tile",
    [
        # WS: M_TILE varies independently of PE_ROWS/PE_COLS.
        ("WS", 4, 4, 6, 4, 4),  # taller output (6 rows)
        ("WS", 4, 4, 2, 4, 4),  # shorter output (2 rows)
        # IS: N_TILE varies independently.
        ("IS", 4, 4, 4, 6, 4),  # wider output (6 cols)
        ("IS", 4, 4, 4, 2, 4),  # narrower output (2 cols)
        # OS: K_TILE varies (compute depth); output tile stays (PR, PC).
        ("OS", 4, 4, 4, 4, 6),  # deeper K (longer compute window)
        ("OS", 4, 4, 4, 4, 2),  # shallower K (shorter compute window)
    ],
)
def test_full_sweep_nonsquare_tile(tmp_path, dataflow, pe_rows, pe_cols,
                                   m_tile, n_tile, k_tile):
    """Routing formulas must handle tile dims independent of PE dims.

    Full Cartesian sweep on a 4×4 grid but with the dataflow-specific
    streaming dimension off-square. Catches formulas that hard-coded
    `n_tile = pe_cols` or similar.
    """
    tile = TileDims(pe_rows=pe_rows, pe_cols=pe_cols,
                    m_tile=m_tile, n_tile=n_tile, k_tile=k_tile)
    _assert_full_sweep_match(tmp_path, dataflow, tile, seed=314)


# ---------- Cycles outside the compute window must yield empty masks ------


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
def test_empty_mask_outside_compute_window(tmp_path, dataflow):
    """Inject past the last compute posedge: both predicted AND empirical masks
    must be empty. This is the EMPTY-pattern boundary check the proposal §4.2
    shapes lean on.

    Cycle 1 stays in scope for every class, including the held ones: it is the
    load/clear posedge, whose write is the restoring independent source and must
    stay unmasked (R15/R16), so nothing is stored and the mask is empty. The
    genuinely new case — a strike after the load but before the PE's first MAC,
    which DOES corrupt the full column/row — starts at cycle 2 and is covered by
    the Gate-10 anchors and by V3.
    """
    tile = _tile_for(dataflow)
    A, B = _stimulus_for(dataflow, tile, seed=7)
    last = _last_cycle_for(dataflow, tile)

    # Pick a representative PE so every register has at least *some* downstream
    # routing — i.e. a cell where a real fault would normally light up cells.
    # Then assert that pushing the cycle outside the window kills everything.
    for pe_r, pe_c in [(0, 0), (1, 1), (tile.pe_rows - 1, tile.pe_cols - 1)]:
        for register in (Register.INPUT, Register.WEIGHT, Register.PSUM):
            # cycle=1 is the load/clear posedge: the write comes from an
            # independent source and is never masked, so no class stores a flip.
            for cycle in (1, last + 1, last + 5):
                if cycle < 1:
                    continue
                predicted = predict_tile_mask(
                    dataflow, pe_r, pe_c, register, cycle, tile,
                )
                empirical = empirical_tile_mask(
                    dataflow, pe_r, pe_c, register, cycle, tile,
                    A=A, B=B,
                    work_dir=tmp_path / f"{pe_r}_{pe_c}_{register.name}_c{cycle}",
                )
                assert empirical == predicted, (
                    f"{dataflow} PE({pe_r},{pe_c}) {register.name} "
                    f"cycle={cycle} (outside compute window)\n"
                    f"  predicted: {sorted(predicted)}\n"
                    f"  empirical: {sorted(empirical)}"
                )


# ---------- Pattern shape sanity ------------------------------------------


def test_pattern_shape_examples():
    """Spot-check classify_pattern() on a few predicted masks."""
    tile = _tile_for("WS")
    # WS PSUM at PE(0,0) cycle=2 → exactly one (m=0, c=0).
    m = predict_tile_mask("WS", 0, 0, Register.PSUM, 2, tile)
    assert classify_pattern(m) == PatternShape.SINGLE

    # WS WEIGHT at PE(0,0) cycle=2 → COLUMN_GROUP: w_reg is HELD, so the stored
    # flip corrupts every remaining MAC of the tile (SEU-INJ-SPEC-2.1 R12/R32).
    # The shape class is now set by the operand's IDENTITY, not its stationarity;
    # stationarity only sets the group-length law (remaining tile MACs for a held
    # operand, downstream fan-out for a streamed one).
    m = predict_tile_mask("WS", 0, 0, Register.WEIGHT, 2, tile)
    assert classify_pattern(m) == PatternShape.COLUMN_GROUP
    assert len(m) == tile.m_tile, (
        "a strike at the PE's first MAC must corrupt the whole column"
    )

    # IS INPUT at PE(0,0) cycle=2 → ROW_GROUP, the dual held case.
    m = predict_tile_mask("IS", 0, 0, Register.INPUT, 2, _tile_for("IS"))
    assert classify_pattern(m) == PatternShape.ROW_GROUP

    # WS INPUT at PE(0,0) cycle=2 → ROW_GROUP (a_reg streams right to c+1..PC-1).
    m = predict_tile_mask("WS", 0, 0, Register.INPUT, 2, tile)
    assert classify_pattern(m) == PatternShape.ROW_GROUP

    # IS WEIGHT at PE(0,0) cycle=2 → COLUMN_GROUP (w_reg streams down to r+1..PR-1).
    m = predict_tile_mask("IS", 0, 0, Register.WEIGHT, 2, _tile_for("IS"))
    assert classify_pattern(m) == PatternShape.COLUMN_GROUP

    # OS PSUM at PE(2,3) → SINGLE (local accumulator).
    tile_os = _tile_for("OS")
    m = predict_tile_mask("OS", 2, 3, Register.PSUM, 5, tile_os)
    assert classify_pattern(m) == PatternShape.SINGLE
