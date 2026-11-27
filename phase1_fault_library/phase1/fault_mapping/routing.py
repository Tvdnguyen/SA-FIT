"""Step 1 of proposal §3.1.2's 3-step spatial mapping.

`predict_tile_mask(dataflow, pe_r, pe_c, register, cycle, tile_dims)` returns
the set of `(i, j)` coordinates on the SA's 2D GEMM output tile that are
corrupted by a single MSB bit-flip at:
  - PE position (pe_r, pe_c)
  - target register (INPUT / WEIGHT / PSUM)
  - local cycle index (testbench convention: cycle 1 = first posedge after
    rst is released = the load/clear posedge; cycle 2 = first compute
    posedge; ...).

Cycle semantics match the `cycle_idx` driven by `tb_pe_*_faulty.v`. Each
formula is derived from the per-dataflow data routing (row-skew / col-skew,
psum chain direction, stationary register placement) — see Gate 10's test
file for hand-computed examples that anchor the derivations.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Register(IntEnum):
    INPUT  = 0   # WS:a_reg / IS:in_reg / OS:a_reg
    WEIGHT = 1   # WS:w_reg / IS:w_reg  / OS:b_reg
    PSUM   = 2   # all dataflows: psum_reg


class PatternShape(IntEnum):
    SINGLE        = 0   # exactly one (i, j) cell
    ROW_GROUP     = 1   # multiple (i, j) on the same i (= same GEMM row)
    COLUMN_GROUP  = 2   # multiple (i, j) on the same j (= same GEMM col)
    DIAGONAL      = 3   # IS WEIGHT: (i+d, j+d) chain
    EMPTY         = 4   # fault has no observable effect on this tile


@dataclass(frozen=True)
class TileDims:
    """Tile dimensions seen by a single SA pass.

    For WS:   M_TILE rows × PE_COLS cols ; K=PE_ROWS streamed inside the pass.
    For IS:   PE_ROWS rows × N_TILE cols ; K=PE_COLS streamed inside the pass.
    For OS:   PE_ROWS rows × PE_COLS cols ; K=K_TILE streamed inside the pass.

    The (M, N) here are the output-tile dims; (K) is the contraction depth.
    """
    pe_rows: int
    pe_cols: int
    m_tile: int       # output-tile rows
    n_tile: int       # output-tile cols
    k_tile: int       # contraction depth in this pass


# ---------- per-dataflow predictions ---------------------------------------


def _ws_tile_mask(
    pe_r: int, pe_c: int, register: Register, cycle: int, t: TileDims
) -> set[tuple[int, int]]:
    """WS routing.

    Tile = (M_TILE, PE_COLS). Compute cycles start at cycle=2 (cycle 1 = w_load).
    PE(r,c) at compute cycle T contributes to (m=T-2-r-c, n=c) using A[m, r] *
    W[r, c]; a streams right, psum streams down.
    """
    PR, PC, MT = t.pe_rows, t.pe_cols, t.m_tile

    if register == Register.PSUM:
        m = cycle - 2 - pe_r - pe_c
        if 0 <= m < MT:
            return {(m, pe_c)}
        return set()

    if register == Register.INPUT:
        # a_reg post-edge flip propagates right to PE(r, c+1..PC-1).
        m = cycle - 2 - pe_r - pe_c
        if not (0 <= m < MT):
            return set()
        return {(m, pe_c + d) for d in range(1, PC - pe_c)}

    # WEIGHT: HELD operand, storage-cell SEU (SEU-INJ-SPEC-2.1 R19, Variant A).
    # The flip is stored into w_reg and persists until the next w_load, so EVERY
    # remaining MAC of the tile consumes the corrupted weight. PE(r,c) sweeps
    # output rows m over time at a fixed column n = pe_c, hence a column_group
    # {(m, pe_c) : m_tau <= m < MT}, whose length MT - m_tau decays linearly with
    # the strike cycle.
    #
    # A strike BEFORE the PE's first MAC but AFTER the load (2 <= cycle, m_tau
    # < 0) lands in the load-to-first-MAC part of the hold interval; the flip is
    # already stored when the first MAC runs, so the whole column is corrupted
    # -> clamp to 0, do not discard.
    #
    # Cycle 1 is the w_load posedge itself, whose write is the RESTORING
    # independent source and is required to stay unmasked (R15/AP3) -- so no
    # flip is stored there and the mask is EMPTY. Mirroring the RTL exactly at
    # this boundary is R14; predicting a full column here would make every
    # empirical run a strict subset of the prediction.
    #
    # A strike after the last MAC (m_tau >= MT) reaches no MAC -> empty.
    if cycle < 2:
        return set()
    m_tau = cycle - 2 - pe_r - pe_c
    if m_tau >= MT:
        return set()
    return {(m, pe_c) for m in range(max(0, m_tau), MT)}


def _is_tile_mask(
    pe_r: int, pe_c: int, register: Register, cycle: int, t: TileDims
) -> set[tuple[int, int]]:
    """IS routing.

    Tile = (PE_ROWS, N_TILE). Compute cycles start at cycle=2 (cycle 1 = in_load).
    Weights stream TOP-DOWN with column-skew of `c`, AND incur an additional
    `r` cycle delay propagating from PE(0,c) to PE(r,c). Result:
      PE(r,c) at compute cycle T = j + r + c + 2 contributes
        A[r, c] (stationary) * B[c, j = T - 2 - r - c]   to C[r, j].
    Capture: C[r, j] is read out from psum_bus[r] at cycle j + r + PE_COLS + 1
    (psum streams LEFT-to-RIGHT through PE(r, 0..PE_COLS-1)).
    """
    PR, PC, NT = t.pe_rows, t.pe_cols, t.n_tile

    if register == Register.PSUM:
        # psum_reg flip post-edge at cycle τ corrupts the running C[r, j] partial
        # being accumulated at PE(r, c). It then propagates right and lands in
        # the final C[r, j] readout.
        j = cycle - 2 - pe_r - pe_c
        if 0 <= j < NT:
            return {(pe_r, j)}
        return set()

    if register == Register.INPUT:
        # HELD operand, storage-cell SEU (SEU-INJ-SPEC-2.1 R19, Variant A). The
        # flip is stored into in_reg and persists until the next in_load, so
        # every remaining MAC of the tile consumes the corrupted input. PE(r,c)
        # sweeps output columns j over time at a fixed row i = pe_r, hence a
        # row_group {(pe_r, j) : j_tau <= j < NT} of length NT - j_tau.
        # Clamp-to-zero for a strike after the load but before the PE's first
        # MAC; EMPTY at the in_load posedge itself (cycle 1), whose write must
        # stay unmasked (R16/AP3); EMPTY once past the last MAC. See the WS
        # WEIGHT branch for the full rationale.
        if cycle < 2:
            return set()
        j_tau = cycle - 2 - pe_r - pe_c
        if j_tau >= NT:
            return set()
        return {(pe_r, j) for j in range(max(0, j_tau), NT)}

    # WEIGHT: corrupted w_reg at PE(r,c) post-edge of cycle τ propagates DOWN
    # column c. PE(r+d, c).w_in at cycle τ+d carries the same corrupted B value
    # (originally B[c, j_orig = τ-2-r-c]). PE(r+d, c) at cycle τ+d MACs against
    # the stationary A[r+d, c] and contributes to C[r+d, j = (τ+d)-2-(r+d)-c
    # = τ-2-r-c = j_orig]. All downstream PEs share the same j -> COLUMN_GROUP.
    j_orig = cycle - 2 - pe_r - pe_c
    if not (0 <= j_orig < NT):
        return set()
    return {(pe_r + d, j_orig) for d in range(1, PR - pe_r)}


def _os_tile_mask(
    pe_r: int, pe_c: int, register: Register, cycle: int, t: TileDims
) -> set[tuple[int, int]]:
    """OS routing.

    Tile = (PE_ROWS, PE_COLS). Compute cycles start at cycle=2 (cycle 1 = clear,
    which synchronously zeros every register and DOES NOT honour MSB-flip
    injection — see pe_os_faulty.v). The streamed contraction depth is
    `k_tile`; the testbench drives compute posedges with cycle_idx in
    [2, k_tile + pe_rows + pe_cols - 1] inclusive.

    PE(r,c) at compute cycle T = 2+r+c+k computes A[r, k] * B[k, c],
    accumulating locally into psum_reg. a streams right, b streams down.
    """
    PR, PC = t.pe_rows, t.pe_cols
    # No posedge outside [2, last_cycle_idx_max] propagates a flip; cycle 1
    # is the clear posedge and forces all regs to zero regardless of inject.
    last_cycle_idx = t.k_tile + PR + PC - 1
    if not (2 <= cycle <= last_cycle_idx):
        return set()

    if register == Register.PSUM:
        # Local accumulator corruption at any cycle in the compute window —
        # whether or not PE(r,c) is mid-MAC — XORs onto psum_reg. The
        # corruption then persists through later MAC additions (a*b + psum)
        # and into the final C[r,c] readout.
        return {(pe_r, pe_c)}

    if register == Register.INPUT:
        # a_reg flip forwards right to PE(r, c+d) at cycle cycle+d for one cycle.
        # Each downstream PE's MAC at that cycle uses corrupted a, contributing
        # to its own C[r, c+d].
        mask: set[tuple[int, int]] = set()
        for d in range(1, PC - pe_c):
            # the downstream PE must actually be in its compute window at cycle+d.
            local_k = (cycle + d) - 2 - pe_r - (pe_c + d)
            if 0 <= local_k < t.k_tile:
                mask.add((pe_r, pe_c + d))
        return mask

    # WEIGHT: b_reg flip forwards DOWN to PE(r+d, c).
    mask = set()
    for d in range(1, PR - pe_r):
        local_k = (cycle + d) - 2 - (pe_r + d) - pe_c
        if 0 <= local_k < t.k_tile:
            mask.add((pe_r + d, pe_c))
    return mask


# ---------- public API -----------------------------------------------------


_DISPATCH = {
    "WS": _ws_tile_mask,
    "IS": _is_tile_mask,
    "OS": _os_tile_mask,
}


def predict_tile_mask(
    dataflow: str,
    pe_r: int,
    pe_c: int,
    register: Register | int,
    cycle: int,
    tile: TileDims,
) -> set[tuple[int, int]]:
    """Return the set of corrupted (i, j) on the GEMM output tile."""
    if dataflow not in _DISPATCH:
        raise ValueError(f"unknown dataflow {dataflow!r}; expected WS / IS / OS")
    if not isinstance(register, Register):
        register = Register(int(register))
    if not (0 <= pe_r < tile.pe_rows and 0 <= pe_c < tile.pe_cols):
        raise ValueError(f"PE({pe_r},{pe_c}) outside {tile.pe_rows}x{tile.pe_cols}")
    if cycle < 1:
        raise ValueError(f"cycle must be >= 1, got {cycle}")
    return _DISPATCH[dataflow](pe_r, pe_c, register, cycle, tile)


def classify_pattern(mask: set[tuple[int, int]]) -> PatternShape:
    """Classify a tile mask into one of the proposal §4.2 pattern shapes."""
    if not mask:
        return PatternShape.EMPTY
    if len(mask) == 1:
        return PatternShape.SINGLE
    rows = {i for (i, _) in mask}
    cols = {j for (_, j) in mask}
    if len(rows) == 1:
        return PatternShape.ROW_GROUP
    if len(cols) == 1:
        return PatternShape.COLUMN_GROUP
    # Anti/main diagonal? Check (i_k - i_0) == (j_k - j_0) for ordered points.
    pts = sorted(mask)
    di = pts[1][0] - pts[0][0]
    dj = pts[1][1] - pts[0][1]
    if di != 0 and all(
        (p[0] - pts[0][0]) == (k * di) and (p[1] - pts[0][1]) == (k * dj)
        for k, p in enumerate(pts)
    ):
        return PatternShape.DIAGONAL
    return PatternShape.ROW_GROUP  # fallback bucket; refine if needed
