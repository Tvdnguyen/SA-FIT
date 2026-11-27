"""Which operand does a corrupted MAC multiply against? (SEU-INJ-SPEC-2.1 R31)

`predict_tile_mask` says *which* GEMM cells a strike can reach. This module
says, for each of those cells, the value of the **other** factor in the MAC
that carries the corruption there.

That value is what decides whether the cell shows up in the empirical diff.
A bit-b flip perturbs the struck operand by exactly `±2^b` (two's-complement
XOR), so the error deposited in cell `(i, j)` is `co_operand · (±2^b)`, and
INT32 accumulation is exact — no rounding, no saturation (rule 08). Hence

    cell missing from the empirical diff  ⟺  co_operand == 0

with no value-dependent cancellation path in either direction. R31.2 turns
that biconditional into a machine check: every cell that `predict_tile_mask`
claims but the RTL did not corrupt MUST have a zero co-operand. A single
counter-example falsifies Lemma `lem:bitindep` and stops the campaign, because
Phase 2 reuses one MSB-derived mask across all eight bit tiers on the strength
of it.

`partial_sum` has no co-operand: the accumulator corruption is *additive*, so
it reaches its cell whatever the data is. `cooperand_at` returns `None` there,
and the caller must treat any dropped psum cell as a violation rather than as
an excused zero.

Index conventions are taken from `routing.py` (the mask formulas) and
`golden_cache.py::tile_for_pass_*` (the operand slicing); the two must agree,
which is exactly what the tests in `test_gate_v4_cooperand.py` pin down.

    WS   C[m, n] += A_sub[m, k] · B_sub[k, n]   held: B_sub[pe_r, pe_c]
         A_sub (m_chunk_size, PE_ROWS)   B_sub (PE_ROWS, PE_COLS)
    IS   C[i, j] += A_sub[i, k] · B_sub[k, j]   held: A_sub[pe_r, pe_c]
         A_sub (PE_ROWS, PE_COLS)        B_sub (PE_COLS, n_chunk_size)
    OS   C[i, n] += A_sub[i, k] · B_sub[k, n]   held: psum (no operand)
         A_sub (PE_ROWS, k_chunk_size)   B_sub (k_chunk_size, PE_COLS)
"""

from __future__ import annotations

import numpy as np

from .routing import Register, TileDims


class CooperandUndefined(Exception):
    """The requested cell is not reachable from that strike.

    Raised rather than returned so a caller cannot silently read it as "zero"
    and excuse a dropped cell it never predicted in the first place.
    """


def cooperand_at(
    dataflow: str,
    pe_r: int,
    pe_c: int,
    register: Register | int,
    cycle: int,
    tile: TileDims,
    cell: tuple[int, int],
    A_sub: np.ndarray,
    B_sub: np.ndarray,
) -> int | None:
    """Value multiplying the corrupted operand on its way into `cell`.

    `cell` is tile-local `(i, j)`, i.e. an element of
    `predict_tile_mask(dataflow, pe_r, pe_c, register, cycle, tile)`.

    Returns the INT8 co-operand as a Python int, or `None` for `partial_sum`
    (additive corruption, no multiplicative gate).
    """
    if not isinstance(register, Register):
        register = Register(int(register))
    i, j = cell

    if register == Register.PSUM:
        return None

    if dataflow == "WS":
        return _ws(pe_r, pe_c, register, cycle, tile, i, j, A_sub, B_sub)
    if dataflow == "IS":
        return _is(pe_r, pe_c, register, cycle, tile, i, j, A_sub, B_sub)
    if dataflow == "OS":
        return _os(pe_r, pe_c, register, cycle, tile, i, j, A_sub, B_sub)
    raise ValueError(f"unknown dataflow {dataflow!r}; expected WS / IS / OS")


# ---------- per-dataflow -----------------------------------------------------


def _ws(pe_r, pe_c, register, cycle, tile, i, j, A_sub, B_sub) -> int:
    if register == Register.WEIGHT:
        # Held w_reg = B_sub[pe_r, pe_c]. It stays in place while the PE sweeps
        # output rows, so every corrupted cell sits in column pe_c and the
        # co-operand is the activation that arrives for that row: A_sub[m, pe_r].
        if j != pe_c:
            raise CooperandUndefined(
                f"WS weight strike at PE({pe_r},{pe_c}) cannot reach column {j}"
            )
        return int(A_sub[i, pe_r])

    # INPUT: a_reg holds A_sub[m, pe_r] and streams RIGHT. At PE(pe_r, j) it
    # meets that PE's stationary weight, so the co-operand is B_sub[pe_r, j].
    m = cycle - 2 - pe_r - pe_c
    if i != m or not (pe_c < j < tile.pe_cols):
        raise CooperandUndefined(
            f"WS input strike at PE({pe_r},{pe_c}) cycle {cycle} cannot reach "
            f"({i},{j}); expected row {m}, column in ({pe_c}, {tile.pe_cols})"
        )
    return int(B_sub[pe_r, j])


def _is(pe_r, pe_c, register, cycle, tile, i, j, A_sub, B_sub) -> int:
    if register == Register.INPUT:
        # Held in_reg = A_sub[pe_r, pe_c]; the PE sweeps output columns, so the
        # co-operand is the weight streaming past for column j: B_sub[pe_c, j].
        if i != pe_r:
            raise CooperandUndefined(
                f"IS input strike at PE({pe_r},{pe_c}) cannot reach row {i}"
            )
        return int(B_sub[pe_c, j])

    # WEIGHT: the corrupted B value streams DOWN column pe_c, meeting the held
    # input of each PE below. All those MACs land in the same output column
    # j_orig, so the co-operand varies with the row: A_sub[i, pe_c].
    j_orig = cycle - 2 - pe_r - pe_c
    if j != j_orig or not (pe_r < i < tile.pe_rows):
        raise CooperandUndefined(
            f"IS weight strike at PE({pe_r},{pe_c}) cycle {cycle} cannot reach "
            f"({i},{j}); expected column {j_orig}, row in ({pe_r}, {tile.pe_rows})"
        )
    return int(A_sub[i, pe_c])


def _os(pe_r, pe_c, register, cycle, tile, i, j, A_sub, B_sub) -> int:
    # Both operands stream; the contraction index k rides along with the
    # corrupted value (each hop costs one cycle and one PE), so k is the same
    # at every downstream PE as it was at the struck one.
    k = cycle - 2 - pe_r - pe_c

    if register == Register.INPUT:
        # a_reg = A_sub[pe_r, k] streams RIGHT into PE(pe_r, j).
        if i != pe_r or not (pe_c < j < tile.pe_cols):
            raise CooperandUndefined(
                f"OS input strike at PE({pe_r},{pe_c}) cycle {cycle} cannot "
                f"reach ({i},{j})"
            )
        return int(B_sub[k, j])

    # WEIGHT: b_reg = B_sub[k, pe_c] streams DOWN into PE(i, pe_c).
    if j != pe_c or not (pe_r < i < tile.pe_rows):
        raise CooperandUndefined(
            f"OS weight strike at PE({pe_r},{pe_c}) cycle {cycle} cannot "
            f"reach ({i},{j})"
        )
    return int(A_sub[i, k])
