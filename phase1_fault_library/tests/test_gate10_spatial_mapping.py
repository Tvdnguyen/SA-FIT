"""Gate 10 — Analytical 3-step spatial mapping (proposal §3.1.2).

Hand-computed expected tile masks for each (dataflow, register, PE, cycle)
plus inverse col2im round-trip checks. These tests anchor the analytical
formulas in `phase1/fault_mapping/routing.py` — Gate 11 (next) will
cross-check the same predictions against faulty SA RTL.

Tile convention (cycle index matches `tb_pe_*_faulty.v`'s `cycle_idx`):
  cycle 1 = load / clear posedge (no MAC).
  cycle 2 = first compute posedge.
  …
"""

from __future__ import annotations

import pytest

from phase1.fault_mapping import (
    PatternShape,
    Register,
    classify_pattern,
    conv2d_gemm_mask_to_feature_map_mask,
    linear_gemm_mask_to_feature_map_mask,
    predict_tile_mask,
    tile_mask_to_layer_gemm_mask,
)
from phase1.fault_mapping.inverse_col2im import ConvParams
from phase1.fault_mapping.routing import TileDims


# Default tile used across most cases: 4x4 PE, M_TILE=N_TILE=K_TILE=4.
TILE_4 = TileDims(pe_rows=4, pe_cols=4, m_tile=4, n_tile=4, k_tile=4)


# =========================================================================
# WS — single tile, hand-computed masks
# =========================================================================
# WS PE(r,c) at compute cycle T contributes A[T-2-r-c, r] * W[r,c] to C[m=T-2-r-c, n=c].

@pytest.mark.parametrize(
    "pe_r,pe_c,cycle,register,expected,shape",
    [
        # ---- PSUM (single fault) ----------------------------------------
        (0, 0, 2, Register.PSUM, {(0, 0)}, PatternShape.SINGLE),
        (3, 3, 8, Register.PSUM, {(0, 3)}, PatternShape.SINGLE),
        (1, 2, 6, Register.PSUM, {(1, 2)}, PatternShape.SINGLE),
        # cycle outside compute window → empty
        (0, 0, 1, Register.PSUM, set(), PatternShape.EMPTY),
        (0, 0, 7, Register.PSUM, set(), PatternShape.EMPTY),  # m=5 > M_TILE-1

        # ---- INPUT (row group, columns c+1..PE_COLS-1) ------------------
        # PE(0,0) cycle 2 → m=0; downstream cols c+1..3 → (0,1),(0,2),(0,3).
        (0, 0, 2, Register.INPUT, {(0, 1), (0, 2), (0, 3)}, PatternShape.ROW_GROUP),
        # PE(0,3) cycle 5 → m=0 but no downstream col → empty.
        (0, 3, 5, Register.INPUT, set(), PatternShape.EMPTY),
        # PE(2,1) cycle 6 → m = 6-2-2-1 = 1, downstream cols 2..3 → (1,2),(1,3).
        (2, 1, 6, Register.INPUT, {(1, 2), (1, 3)}, PatternShape.ROW_GROUP),

        # ---- WEIGHT: HELD operand (SEU-INJ-SPEC-2.1 R19, Variant A).
        #      The flip is stored in w_reg and survives to the next w_load, so
        #      every remaining MAC of the tile is corrupted. PE(r,c) sweeps
        #      output rows m at a fixed column n = pe_c, giving a column_group
        #      {(m, pe_c) : max(0, m_tau) <= m < MT} of length MT - m_tau.
        #      The support therefore DECAYS LINEARLY with the strike cycle.
        # PE(0,0) cycle 2 → m_tau=0 → the whole column (4 cells).
        (0, 0, 2, Register.WEIGHT,
         {(0, 0), (1, 0), (2, 0), (3, 0)}, PatternShape.COLUMN_GROUP),
        # PE(0,0) cycle 4 → m_tau=2 → 2 cells.
        (0, 0, 4, Register.WEIGHT, {(2, 0), (3, 0)}, PatternShape.COLUMN_GROUP),
        # PE(0,0) cycle 5 → m_tau=3 = MT-1 → the last MAC only (V3 boundary).
        (0, 0, 5, Register.WEIGHT, {(3, 0)}, PatternShape.SINGLE),
        # PE(0,0) cycle 6 → m_tau=4 >= MT → strike after the last MAC → empty.
        (0, 0, 6, Register.WEIGHT, set(), PatternShape.EMPTY),
        # PE(1,1) cycle 5 → m_tau=1 → 3 cells.
        (1, 1, 5, Register.WEIGHT,
         {(1, 1), (2, 1), (3, 1)}, PatternShape.COLUMN_GROUP),
        # PE(1,1) cycle 3 → m_tau=-1: the strike lands in the load-to-first-MAC
        # part of the hold, so the flip is already stored when the first MAC
        # runs → the FULL column, not empty (R19 clamp-to-zero).
        (1, 1, 3, Register.WEIGHT,
         {(0, 1), (1, 1), (2, 1), (3, 1)}, PatternShape.COLUMN_GROUP),
    ],
)
def test_ws_tile_mask(pe_r, pe_c, cycle, register, expected, shape):
    mask = predict_tile_mask("WS", pe_r, pe_c, register, cycle, TILE_4)
    assert mask == expected, f"WS({pe_r},{pe_c}) cycle={cycle} reg={register.name}"
    assert classify_pattern(mask) == shape


# =========================================================================
# IS — single tile, hand-computed masks
# =========================================================================
# Weights stream TOP-DOWN with column-skew of `c` AND an additional `r`
# cycle delay propagating from PE(0,c) to PE(r,c). So:
#   PE(r,c) at compute cycle T = j + r + c + 2 contributes
#     A[r, c] (stationary) * B[c, j = T - 2 - r - c]  to C[r, j].
# psum streams LEFT-to-RIGHT: C[r, j] is captured at psum_bus[r] at cycle
# j + r + PE_COLS + 1.

@pytest.mark.parametrize(
    "pe_r,pe_c,cycle,register,expected,shape",
    [
        # ---- PSUM (single fault) ----------------------------------------
        # PE(0,0) cycle 2 → j = 2-2-0-0 = 0 → {(0,0)}.
        (0, 0, 2, Register.PSUM, {(0, 0)}, PatternShape.SINGLE),
        # PE(2,1) cycle 5 → j = 5-2-2-1 = 0 → {(2,0)}.
        (2, 1, 5, Register.PSUM, {(2, 0)}, PatternShape.SINGLE),
        # PE(1,1) cycle 6 → j = 6-2-1-1 = 2 → {(1,2)}.
        (1, 1, 6, Register.PSUM, {(1, 2)}, PatternShape.SINGLE),
        # PE(3,3) cycle 5 → j = 5-2-3-3 = -3 → empty (no MAC in window).
        (3, 3, 5, Register.PSUM, set(), PatternShape.EMPTY),
        # PE(0,0) cycle 1 (in_load) → no MAC → empty.
        (0, 0, 1, Register.PSUM, set(), PatternShape.EMPTY),

        # ---- INPUT: HELD operand (R19, Variant A) — the dual of WS weight.
        #      in_reg keeps the flip until the next in_load, and PE(r,c) sweeps
        #      output columns j at a fixed row i = pe_r, giving a row_group
        #      {(pe_r, j) : max(0, j_tau) <= j < NT} of length NT - j_tau.
        # PE(0,0) cycle 2 → j_tau=0 → the whole row (4 cells).
        (0, 0, 2, Register.INPUT,
         {(0, 0), (0, 1), (0, 2), (0, 3)}, PatternShape.ROW_GROUP),
        # PE(0,0) cycle 5 → j_tau=3 = NT-1 → the last MAC only (V3 boundary).
        (0, 0, 5, Register.INPUT, {(0, 3)}, PatternShape.SINGLE),
        # PE(3,3) cycle 9 → j_tau=1 → 3 cells.
        (3, 3, 9, Register.INPUT,
         {(3, 1), (3, 2), (3, 3)}, PatternShape.ROW_GROUP),
        # PE(0,3) cycle 6 → j_tau=1 → 3 cells.
        (0, 3, 6, Register.INPUT,
         {(0, 1), (0, 2), (0, 3)}, PatternShape.ROW_GROUP),
        # PE(0,0) cycle 6 → j_tau=4 ≥ NT → strike after the last MAC → empty.
        (0, 0, 6, Register.INPUT, set(), PatternShape.EMPTY),

        # ---- WEIGHT (streamed w_reg propagates DOWN col c) ---------------
        # The corrupted value carries the original B[c, j_orig=τ-2-r-c] and
        # downstream PEs at PE(r+d, c) all contribute to C[r+d, j_orig]:
        # SAME j across PE rows → COLUMN_GROUP.
        # PE(0,0) cycle 2: j_orig = 0; downstream d=1..3 → COLUMN_GROUP at j=0.
        (0, 0, 2, Register.WEIGHT,
         {(1, 0), (2, 0), (3, 0)},
         PatternShape.COLUMN_GROUP),
        # PE(0,0) cycle 4: j_orig = 2; downstream d=1..3 → COLUMN_GROUP at j=2.
        (0, 0, 4, Register.WEIGHT,
         {(1, 2), (2, 2), (3, 2)},
         PatternShape.COLUMN_GROUP),
        # PE(2,0) cycle 4: j_orig = 0; downstream d=1 → SINGLE at (3, 0).
        (2, 0, 4, Register.WEIGHT, {(3, 0)}, PatternShape.SINGLE),
        # PE(2,0) cycle 2: j_orig = -2 → empty (cycle too early).
        (2, 0, 2, Register.WEIGHT, set(), PatternShape.EMPTY),
        # PE(3,0) cycle 5: no downstream PEs → empty.
        (3, 0, 5, Register.WEIGHT, set(), PatternShape.EMPTY),
    ],
)
def test_is_tile_mask(pe_r, pe_c, cycle, register, expected, shape):
    mask = predict_tile_mask("IS", pe_r, pe_c, register, cycle, TILE_4)
    assert mask == expected, f"IS({pe_r},{pe_c}) cycle={cycle} reg={register.name}"
    assert classify_pattern(mask) == shape


# =========================================================================
# OS — single tile, hand-computed masks
# =========================================================================
# OS PE(r,c) at compute cycle T = 2+r+c+k contributes A[r,k] * B[k,c] to C[r,c].
# psum is LOCAL; corruption stays at that PE only (SINGLE).

@pytest.mark.parametrize(
    "pe_r,pe_c,cycle,register,expected,shape",
    [
        # PSUM → just (r, c) (local accumulator).
        (0, 0, 2, Register.PSUM, {(0, 0)}, PatternShape.SINGLE),
        (3, 3, 5, Register.PSUM, {(3, 3)}, PatternShape.SINGLE),

        # INPUT (a_reg) forwards right one PE per cycle, each downstream PE's
        # MAC at cycle N+d uses corrupted a, contributing to (r, c+d) IF that
        # PE is in its compute window.
        # PE(0,0) cycle 2 → d=1..3, each PE(0, 0+d) checked at cycle 2+d:
        #   k_local for PE(0,1) at cycle 3 = 3-2-0-1 = 0 ∈ [0,4) ✓ → (0,1)
        #   PE(0,2) at cycle 4 = 4-2-0-2 = 0 ✓ → (0,2)
        #   PE(0,3) at cycle 5 = 5-2-0-3 = 0 ✓ → (0,3)
        (0, 0, 2, Register.INPUT,
         {(0, 1), (0, 2), (0, 3)},
         PatternShape.ROW_GROUP),
        # PE(0,0) cycle 5 (its last MAC, k=3): a_reg post-edge corrupted →
        # forwards to PE(0,1) at cycle 6 (k=3, in window) → (0,1);
        # PE(0,2) at cycle 7 (k=3) → (0,2); PE(0,3) at cycle 8 (k=3) → (0,3).
        (0, 0, 5, Register.INPUT,
         {(0, 1), (0, 2), (0, 3)},
         PatternShape.ROW_GROUP),
        # PE(1,0) cycle 3 → d=1..3:
        #   PE(1,1) at cycle 4 = k=1 ✓ → (1,1)
        #   PE(1,2) at cycle 5 = k=1 ✓ → (1,2)
        #   PE(1,3) at cycle 6 = k=1 ✓ → (1,3)
        (1, 0, 3, Register.INPUT,
         {(1, 1), (1, 2), (1, 3)},
         PatternShape.ROW_GROUP),

        # WEIGHT (b_reg) forwards down col, similar pattern.
        # PE(0,0) cycle 2 → d=1..3:
        #   PE(1,0) at cycle 3 = k=0 ✓ → (1,0)
        #   PE(2,0) at cycle 4 = k=0 ✓ → (2,0)
        #   PE(3,0) at cycle 5 = k=0 ✓ → (3,0)
        (0, 0, 2, Register.WEIGHT,
         {(1, 0), (2, 0), (3, 0)},
         PatternShape.COLUMN_GROUP),
        (2, 2, 6, Register.WEIGHT, {(3, 2)}, PatternShape.SINGLE),
    ],
)
def test_os_tile_mask(pe_r, pe_c, cycle, register, expected, shape):
    mask = predict_tile_mask("OS", pe_r, pe_c, register, cycle, TILE_4)
    assert mask == expected, f"OS({pe_r},{pe_c}) cycle={cycle} reg={register.name}"
    assert classify_pattern(mask) == shape


# =========================================================================
# Step 1.5: tile mask shifted by tile-pass offset
# =========================================================================

def test_tile_mask_to_layer_gemm_mask_shift():
    tile_mask = {(0, 0), (0, 1), (1, 0)}
    # Tile pass at m_chunk_offset=8, n_tile_offset=4 → shifted.
    layer_mask = tile_mask_to_layer_gemm_mask(tile_mask, m_chunk_offset=8, n_tile_offset=4)
    assert layer_mask == {(8, 4), (8, 5), (9, 4)}


def test_tile_mask_to_layer_gemm_mask_identity():
    tile_mask = {(2, 3), (2, 5)}
    layer_mask = tile_mask_to_layer_gemm_mask(tile_mask, 0, 0)
    assert layer_mask == tile_mask


# =========================================================================
# Step 2-3: inverse col2im (Conv2d) and identity (Linear)
# =========================================================================

CONV_TINY = ConvParams(
    N=1, C_in=1, C_out=3, H_in=3, W_in=3,
    kH=1, kW=1, stride_h=1, stride_w=1, pad_h=0, pad_w=0,
)
# H_out=3, W_out=3 → GEMM rows = 1*3*3 = 9, GEMM cols = C_out=3.


@pytest.mark.parametrize(
    "gemm_coords,expected_fm",
    [
        # GEMM row 0 = (n_batch=0, h=0, w=0). col 0 = c_out=0.
        ({(0, 0)}, {(0, 0, 0, 0)}),
        # GEMM row 4 = (0, 1, 1). col 2 = c_out=2.
        ({(4, 2)}, {(0, 2, 1, 1)}),
        # GEMM row 8 = (0, 2, 2). col 0 = c_out=0.
        ({(8, 0)}, {(0, 0, 2, 2)}),
        # A row-group fault (one h,w, many c_out) → many c_out at same spatial.
        ({(4, 0), (4, 1), (4, 2)},
         {(0, 0, 1, 1), (0, 1, 1, 1), (0, 2, 1, 1)}),
        # A column-group fault (many m, one c_out) → many spatial, one c_out.
        ({(0, 1), (1, 1), (2, 1)},
         {(0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, 2)}),
    ],
)
def test_conv2d_gemm_to_feature_map(gemm_coords, expected_fm):
    fm = conv2d_gemm_mask_to_feature_map_mask(gemm_coords, CONV_TINY)
    assert fm == expected_fm


def test_linear_gemm_to_feature_map():
    fm = linear_gemm_mask_to_feature_map_mask(
        {(0, 0), (0, 4), (1, 2)}, n_batch=4, out_features=10,
    )
    assert fm == {(0, 0), (0, 4), (1, 2)}


# =========================================================================
# End-to-end: PE fault → tile mask → layer GEMM mask → feature-map mask
# =========================================================================

def test_end_to_end_ws_input_fault_on_conv1x1():
    """
    Small Conv 1x1: N=1, C_in=1, C_out=3 (matches CONV_TINY but kH=kW=1).
    Layer GEMM = (9 rows × 3 cols). Single tile, no offset.
    WS PE(0,0) INPUT fault at cycle 2 → tile row 0, cols 1..3 corrupted.
    But tile has PE_COLS=4 and N_layer=3, so cols 1..2 are valid (col 3
    would be padded). After shift+col2im → (0, c=1, h=0, w=0) and
    (0, c=2, h=0, w=0).
    """
    tile = TileDims(pe_rows=4, pe_cols=4, m_tile=4, n_tile=4, k_tile=4)
    tile_mask = predict_tile_mask("WS", pe_r=0, pe_c=0, register=Register.INPUT,
                                  cycle=2, tile=tile)
    assert tile_mask == {(0, 1), (0, 2), (0, 3)}
    # Drop entries outside the real (N=9, C_out=3) GEMM frame:
    real_mask = {(m, n) for (m, n) in tile_mask if n < CONV_TINY.C_out}
    assert real_mask == {(0, 1), (0, 2)}
    fm = conv2d_gemm_mask_to_feature_map_mask(real_mask, CONV_TINY)
    assert fm == {(0, 1, 0, 0), (0, 2, 0, 0)}
