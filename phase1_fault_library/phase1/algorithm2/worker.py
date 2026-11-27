"""Algorithm 2 per-task worker.

Given one `Task` and `(LayerData, PassMap, dataflow, pe_rows, pe_cols)`,
returns a fully-realized library row: feature-map mask coordinates +
pattern-shape classification. Optionally cross-checks the empirical
mask against the analytical prediction (Gate 11's invariant, lifted into
production — turn off for raw speed once trust is established).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from ..fault_mapping import (
    PatternShape,
    TileDims,
    classify_pattern,
    conv2d_gemm_mask_to_feature_map_mask,
    empirical_tile_mask,
    linear_gemm_mask_to_feature_map_mask,
    predict_tile_mask,
    tile_mask_to_layer_gemm_mask,
)
from ..fault_mapping.analytical import analytical_tile_mask
from .golden_cache import LayerData
from .pass_resolver import PassCoords, PassMap
from .tasks import Task


_PATTERN_NAMES: dict[PatternShape, str] = {
    PatternShape.SINGLE:       "single",
    PatternShape.ROW_GROUP:    "row_group",
    PatternShape.COLUMN_GROUP: "column_group",
    PatternShape.DIAGONAL:     "diagonal",
    PatternShape.EMPTY:        "empty",
}


@dataclass
class ProcessTaskResult:
    """Library row for one fault trial."""
    pe_r: int
    pe_c: int
    register_name: str
    cycle: int
    mask_coords: list[tuple[int, int, int]]   # (c, h, w)
    n_corrupted: int
    pattern_shape: str


def _tile_dims_for_pass(
    dataflow: str,
    pe_rows: int,
    pe_cols: int,
    pass_map: PassMap,
    coords: PassCoords,
) -> TileDims:
    """The TileDims values the routing formulas and empirical helper expect
    for the specific pass — these define M_TILE / N_TILE / K_TILE for the
    Verilog binary AND the per-dataflow tile output shape.
    """
    if dataflow == "WS":
        return TileDims(
            pe_rows=pe_rows, pe_cols=pe_cols,
            m_tile=pass_map.m_chunk_size,
            n_tile=pass_map.n_chunk_size,
            k_tile=pass_map.k_chunk_size,
        )
    if dataflow == "IS":
        return TileDims(
            pe_rows=pe_rows, pe_cols=pe_cols,
            m_tile=pass_map.m_chunk_size,
            n_tile=pass_map.n_chunk_size,
            k_tile=pass_map.k_chunk_size,
        )
    if dataflow == "OS":
        return TileDims(
            pe_rows=pe_rows, pe_cols=pe_cols,
            m_tile=pass_map.m_chunk_size,
            n_tile=pass_map.n_chunk_size,
            k_tile=pass_map.k_chunk_size,
        )
    raise ValueError(f"unknown dataflow {dataflow!r}")


def _slice_for_pass(
    layer: LayerData,
    dataflow: str,
    pe_rows: int,
    pe_cols: int,
    pass_map: PassMap,
    coords: PassCoords,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch to LayerData's per-dataflow tile slicer."""
    if dataflow == "WS":
        return layer.tile_for_pass_ws(
            coords.m_chunk_idx, coords.k_tile, coords.n_tile,
            pe_rows, pe_cols, pass_map.m_chunk_size,
        )
    if dataflow == "IS":
        return layer.tile_for_pass_is(
            coords.m_chunk_idx, coords.k_tile, coords.n_tile,
            pe_rows, pe_cols, pass_map.n_chunk_size,
        )
    if dataflow == "OS":
        return layer.tile_for_pass_os(
            coords.m_chunk_idx, coords.n_tile, coords.k_tile,
            pe_rows, pe_cols, pass_map.k_chunk_size,
        )
    raise ValueError(f"unknown dataflow {dataflow!r}")


def _feature_map_mask(
    layer: LayerData,
    layer_gemm_mask: Iterable[tuple[int, int]],
) -> set[tuple[int, int, int]]:
    """Apply the dataflow-agnostic step 2-3 (inverse col2im for Conv, or
    identity for Linear). Returns a uniform set of (c, h, w) triples; for
    Linear, c=0 / h=0 are placeholders so the Parquet schema can stay one
    shape across layer types — consumers detect via `layer_type`.

    Precondition: `layer_gemm_mask` MUST be pre-filtered to the real layer
    extent (0 <= m < layer.M, 0 <= n < layer.N for Conv; analogous for
    Linear). The caller in `process_task` already does this filter before
    the cross-check, so this function trusts its input and does not
    re-filter.
    """
    if layer.layer_type == "Conv2d":
        if layer.conv_params is None:
            raise RuntimeError("Conv2d layer has no ConvParams")
        fm = conv2d_gemm_mask_to_feature_map_mask(
            set(layer_gemm_mask), layer.conv_params,
        )
        # fm is set of (n_batch, c_out, h_out, w_out). We drop n_batch (Phase 1
        # uses batch=1) and emit (c, h, w).
        return {(c_out, h, w) for (_n, c_out, h, w) in fm}
    elif layer.layer_type == "Linear":
        fm = linear_gemm_mask_to_feature_map_mask(
            set(layer_gemm_mask),
            n_batch=layer.n_batch, out_features=layer.out_features,
        )
        # Linear: (n_batch, out_feature) → encode as (c=0, h=0, w=out_feature).
        # Stage 2 reads a Linear cell with h==0; the contract is batch 1, so n_b
        # is always 0. Guard the invariant so a future batch>1 driver fails
        # loudly here instead of silently producing rows Stage 2 would misread.
        for (n_b, _n_o) in fm:
            if n_b != 0:
                raise RuntimeError(
                    f"Linear layer {layer.layer_name!r} produced n_batch={n_b} "
                    f"(expected 0 for Phase 1 batch=1 contract). Either drive "
                    f"with batch=1 or extend the schema to carry batch_idx."
                )
        return {(0, 0, n_o) for (_n_b, n_o) in fm}
    raise ValueError(f"unknown layer_type {layer.layer_type!r}")


def process_task(
    task: Task,
    layer: LayerData,
    pass_map: PassMap,
    *,
    dataflow: str,
    pe_rows: int,
    pe_cols: int,
    work_dir: Path | None,
    cross_check: bool = True,
    engine: str = "rtl",
) -> ProcessTaskResult:
    """Run faulty SA + spatial map + classify for ONE fault trial.

    `work_dir` is a per-task scratch directory; the empirical helper writes
    .mem files + golden/faulty output.txt there. Caller is responsible for
    providing a unique dir per task (e.g. parent / f"task_{task_idx}"). It is
    unused (and may be None) when `engine="analytical"`.

    `cross_check=True` asserts predict_tile_mask == empirical_tile_mask at
    the tile level (Gate 11 invariant). Disable once you trust the routing
    formulas — saves ~half the Python overhead of each task.

    `engine` selects how the tile mask is obtained:
      - "rtl"        — golden + faulty vvp, diff the output tensors (ground truth)
      - "analytical" — R31 read constructively (see fault_mapping/analytical.py)
    Everything after the tile mask is shared, so the two engines produce
    identical rows wherever the masks agree. Which is exactly what
    `tests/test_gate13_analytical_engine.py` checks, at production tile dims.
    """
    coords = pass_map.resolve(task.global_cycle)
    tile = _tile_dims_for_pass(dataflow, pe_rows, pe_cols, pass_map, coords)
    A_sub, B_sub = _slice_for_pass(
        layer, dataflow, pe_rows, pe_cols, pass_map, coords,
    )

    if engine == "analytical":
        if cross_check:
            # The analytical mask is DERIVED from predict_tile_mask, so
            # asserting it against predict_tile_mask proves nothing. Refuse
            # rather than run a check that cannot fail.
            raise ValueError(
                "cross_check is circular for engine='analytical': the mask is "
                "predict_tile_mask filtered by the co-operand. Validate against "
                "engine='rtl' instead (compare_libraries.py)."
            )
        empirical_tile = analytical_tile_mask(
            dataflow, task.pe_r, task.pe_c, task.register,
            coords.local_cycle, tile, A=A_sub, B=B_sub,
        )
    elif engine == "rtl":
        if work_dir is None:
            raise ValueError("engine='rtl' needs a work_dir for the simulator")
        empirical_tile = empirical_tile_mask(
            dataflow, task.pe_r, task.pe_c, task.register,
            coords.local_cycle, tile,
            A=A_sub, B=B_sub, work_dir=work_dir,
        )
    else:
        raise ValueError(f"unknown engine {engine!r}; expected rtl / analytical")

    # Shift tile-local mask to the layer GEMM frame, then drop any cell that
    # lies in the SA's pad region (the SA pads to multiples of PE_{ROWS,COLS}
    # / m_chunk_size but the real layer has fewer rows / cols). The
    # analytical routing formulas don't know about padding, so an
    # apples-to-apples cross-check must happen AFTER both masks are
    # filtered to the real layer extent.
    m_offset, n_offset = pass_map.tile_offset(coords)
    empirical_layer = tile_mask_to_layer_gemm_mask(
        empirical_tile, m_offset, n_offset,
    )
    empirical_real = {
        (m, n) for (m, n) in empirical_layer
        if 0 <= m < layer.M and 0 <= n < layer.N
    }

    if cross_check:
        predicted_tile = predict_tile_mask(
            dataflow, task.pe_r, task.pe_c, task.register,
            coords.local_cycle, tile,
        )
        predicted_layer = tile_mask_to_layer_gemm_mask(
            predicted_tile, m_offset, n_offset,
        )
        predicted_real = {
            (m, n) for (m, n) in predicted_layer
            if 0 <= m < layer.M and 0 <= n < layer.N
        }
        # Invariant: empirical ⊆ predicted.
        #   - predicted (routing.py) = SPATIAL REACHABILITY upper bound,
        #     computed from PE/register/cycle/dataflow topology only.
        #   - empirical (faulty RTL diff) = GROUND TRUTH, depends on the
        #     specific data values at that pass.
        # Difference `predicted - empirical` is expected when corruption
        # gets zero-masked (legacy pitfall #2: a MAC with a zero
        # multiplicand produces 0 regardless of the operand corruption,
        # so it doesn't show up in the diff). That's the data's quirk,
        # not a routing bug. The reverse direction (empirical has cells
        # NOT in predicted) IS a routing bug and we raise on it.
        extra_in_empirical = empirical_real - predicted_real
        if extra_in_empirical:
            raise AssertionError(
                f"empirical has cells NOT in predicted (routing bug!) at "
                f"{dataflow} PE({task.pe_r},{task.pe_c}) {task.register.name} "
                f"global_cycle={task.global_cycle} (pass={coords.pass_idx}, "
                f"local={coords.local_cycle})\n"
                f"  layer.M={layer.M}, layer.N={layer.N}\n"
                f"  m_offset={m_offset}, n_offset={n_offset}\n"
                f"  predicted_tile         : {sorted(predicted_tile)}\n"
                f"  predicted_real         : {sorted(predicted_real)}\n"
                f"  empirical_tile         : {sorted(empirical_tile)}\n"
                f"  empirical_real         : {sorted(empirical_real)}\n"
                f"  empirical - predicted  : {sorted(extra_in_empirical)}"
            )

    fm = _feature_map_mask(layer, empirical_real)
    # Classify on the LAYER-FILTERED mask (not the raw tile mask), so the
    # reported pattern_shape always matches what landed in mask_coords. For
    # most layers the two are equivalent; for Linear M=1 the tile mask
    # frequently contains cells that fall in the SA pad region and get
    # filtered out by empirical_real — using empirical_tile here would emit
    # rows like pattern_shape='single' + n_corrupted=0 (the bug the
    # semantic check in verify.py catches).
    shape = classify_pattern(empirical_real)

    return ProcessTaskResult(
        pe_r=task.pe_r,
        pe_c=task.pe_c,
        register_name=task.register_name,
        cycle=task.global_cycle,
        mask_coords=sorted(fm),
        n_corrupted=len(fm),
        pattern_shape=_PATTERN_NAMES[shape],
    )
