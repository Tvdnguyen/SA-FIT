"""Gate 13 — the analytical engine equals the simulator at PRODUCTION tile dims.

This is the gate the whole analytical path rests on, and it exists because of a
specific hole rather than as a formality.

`predict_tile_mask == empirical_tile_mask` is proven exhaustively at
`tile_size = 4` (5 seeds) and `tile_size = 8` (1 seed), and at 16x16 for a
SINGLE cycle -- see `test_gate11_analytical_vs_rtl.py:188, 206, 219`, where the
docstring records why the 16x16 sweep was truncated (~530 ms per vvp call would
have made the full Cartesian ~3 h). But production does not run any of those
dimensions: `pass_resolver.py:222` caps the tiled axis at **64**
(`M_TILE` for WS, `N_TILE` for IS, `K_TILE` for OS). So the equality the
analytical engine depends on has never actually been executed at the geometry
the campaign uses. Rule 08 forbids "it'll work like the smaller one did" -- that
style of extrapolation is what cost the legacy tree weeks.

One gate closes both halves at once. Since

    analytical = predict_tile_mask  INTERSECT  {cell : co-operand != 0}

`analytical == empirical` on real RTL simultaneously proves
  * the routing formulas at production tile dims (Gate 11's claim, extended), and
  * the R31 biconditional at production tile dims (both directions),
which is why this file replaces what an earlier plan split into 13b + 13c.

The stimulus deliberately seeds zeros. With all-non-zero operands the co-operand
filter never removes anything and the test would degenerate into Gate 11,
proving nothing about R31; `test_no_leg_is_vacuous` fails the run if that
happens.

Cost note: vvp time grows sharply with tile size, so the sweep is over PEs and a
representative cycle set rather than the full Cartesian. The `PRODUCTION_TILE`
runs are the point of the gate and are the expensive ones; select them with
`-k production_tile_dims` (no custom marker, so no pytest.ini is needed and the
suite's rootdir is unchanged).
"""

from __future__ import annotations

import numpy as np
import pytest

from phase1.fault_mapping import Register, TileDims
from phase1.fault_mapping.analytical import analytical_tile_mask
from phase1.fault_mapping.empirical import empirical_tile_mask, random_nonzero_int8

PRODUCTION_TILE = 64          # pass_resolver.py:222 -- the dimension in use
REGISTERS = (Register.INPUT, Register.WEIGHT, Register.PSUM)
ZERO_FRACTION = 0.35

_dropped_total = {"n": 0}     # module-level, checked by the non-vacuity test


def _tile(pe_rows: int, pe_cols: int, tile_size: int) -> TileDims:
    return TileDims(pe_rows=pe_rows, pe_cols=pe_cols,
                    m_tile=tile_size, n_tile=tile_size, k_tile=tile_size)


def _shapes(dataflow: str, t: TileDims):
    if dataflow == "WS":
        return (t.m_tile, t.pe_rows), (t.pe_rows, t.pe_cols)
    if dataflow == "IS":
        return (t.pe_rows, t.pe_cols), (t.pe_cols, t.n_tile)
    return (t.pe_rows, t.k_tile), (t.k_tile, t.pe_cols)


def _stimulus(dataflow: str, t: TileDims, seed: int):
    rng = np.random.default_rng(seed)
    a_shape, b_shape = _shapes(dataflow, t)
    A = random_nonzero_int8(a_shape, rng)
    B = random_nonzero_int8(b_shape, rng)
    A[rng.random(a_shape) < ZERO_FRACTION] = 0
    B[rng.random(b_shape) < ZERO_FRACTION] = 0
    return A, B


def _cycles(dataflow: str, t: TileDims) -> list[int]:
    """Boundary-first cycle set: the load posedge, the first and last compute
    cycles, one past the end, and a spread of interior cycles.

    Disagreements between a closed form and hardware live at boundaries, so the
    boundaries are enumerated explicitly rather than left to a stride to hit.
    """
    span = {"WS": t.m_tile, "IS": t.n_tile}.get(dataflow, t.k_tile)
    last = span + t.pe_rows + t.pe_cols - 1
    interior = list(range(2, last + 1, max(1, (last - 2) // 6)))
    return sorted(set([1, 2, 3, last - 1, last, last + 1] + interior))


def _sweep(tmp_path, dataflow: str, t: TileDims, seed: int, pes) -> None:
    A, B = _stimulus(dataflow, t, seed)
    for pe_r, pe_c in pes:
        for register in REGISTERS:
            for cycle in _cycles(dataflow, t):
                analytical = analytical_tile_mask(
                    dataflow, pe_r, pe_c, register, cycle, t, A=A, B=B)
                empirical = empirical_tile_mask(
                    dataflow, pe_r, pe_c, register, cycle, t,
                    A=A, B=B,
                    work_dir=tmp_path / f"{pe_r}_{pe_c}_{register.name}_{cycle}",
                )
                if analytical != empirical:
                    raise AssertionError(
                        f"{dataflow} tile={t.m_tile}/{t.n_tile}/{t.k_tile} "
                        f"PE({pe_r},{pe_c}) {register.name} cycle={cycle} "
                        f"seed={seed}\n"
                        f"  analytical - empirical: "
                        f"{sorted(analytical - empirical)}\n"
                        f"  empirical - analytical: "
                        f"{sorted(empirical - analytical)}\n"
                        f"  The computed library would differ from the "
                        f"simulated one here. Do not generate analytically "
                        f"until this is understood."
                    )
                from phase1.fault_mapping.routing import predict_tile_mask
                _dropped_total["n"] += len(
                    predict_tile_mask(dataflow, pe_r, pe_c, register, cycle, t)
                    - analytical)


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
def test_production_tile_dims_8x8(tmp_path, dataflow):
    """8x8 grid, tile 64 -- TrafficSignNet and LeNet-5 geometry.

    Corner and interior PEs rather than all 64: the formulas are affine in
    (pe_r, pe_c) and Gate 11 already swept every PE at small tile sizes, so what
    is unproven here is the TILE dimension, not the PE index.
    """
    t = _tile(8, 8, PRODUCTION_TILE)
    pes = [(0, 0), (0, 7), (7, 0), (7, 7), (3, 5), (5, 3)]
    _sweep(tmp_path, dataflow, t, seed=2026, pes=pes)


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
def test_production_tile_dims_16x16(tmp_path, dataflow):
    """16x16 grid, tile 64 -- SmallResNet geometry, never swept before."""
    t = _tile(16, 16, PRODUCTION_TILE)
    pes = [(0, 0), (0, 15), (15, 0), (15, 15), (7, 9)]
    _sweep(tmp_path, dataflow, t, seed=2027, pes=pes)


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
def test_production_tile_dims_32x32(tmp_path, dataflow):
    """32x32 grid, tile 64 -- the larger-array libraries (paper F4)."""
    t = _tile(32, 32, PRODUCTION_TILE)
    pes = [(0, 0), (0, 31), (31, 0), (31, 31), (13, 22)]
    _sweep(tmp_path, dataflow, t, seed=2028, pes=pes)


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_small_tiles_full_pe_sweep(tmp_path, dataflow, seed):
    """Every PE at 4x4/tile=4 -- fast regression, keeps the PE index honest."""
    t = _tile(4, 4, 4)
    pes = [(r, c) for r in range(4) for c in range(4)]
    _sweep(tmp_path, dataflow, t, seed=seed, pes=pes)


def test_no_leg_is_vacuous():
    """At least one cell must have been dropped by the co-operand filter.

    If the seeded zeros never mask anything, every assertion above reduces to
    Gate 11 and the R31 half of the claim goes untested while still reporting
    green. Ordered last so the sweeps have run.
    """
    assert _dropped_total["n"] > 0, (
        "no predicted cell was ever filtered out by the co-operand, so this "
        "run proved nothing about R31 -- raise ZERO_FRACTION."
    )
