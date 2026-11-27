"""Reduction index of the struck operand, one per library row (library schema v3).

An operand strike perturbs every cell it reaches by ``co(cell) * (v' - v)``: one
struck INT8 value ``v``, one flip, and per cell the co-operand the corrupted
value multiplies. All of those products share one GEMM reduction index ``k``.
Phase 1 fixes ``k`` from the pass schedule alone, so storing it keeps the
library a table of coordinates (``k`` is a column index of the im2col matrix,
never a value) while letting Stage 2 rebuild the exact faulty point.

    WS   k = k_tile  * PE_ROWS + pe_r                       input and weight
    IS   k = k_tile  * PE_COLS + pe_c                       input and weight
    OS   k = k_chunk * K_CHUNK + (local_cycle - 2 - pe_r - pe_c)
    partial_sum   no co-operand; stored as NO_K

The index convention is the one of ``golden_cache.LayerData`` (im2col row
``c_in*kH*kW + kh*kW + kw``), which is also PyTorch's weight flattening.
``check_rows`` proves the formulas against ``cooperand_at``, the R31 machinery
the RTL campaign was validated with: for every masked cell of the checked rows,
the co-operand read from the pass tile must equal the one ``k`` addresses in
the full GEMM operands.

    python -m phase1.algorithm2.k_index \\
        --library runs/library/small_resnet_WS_PE16x16/L03_Conv2d_block2_conv1.parquet \\
        --tmap    runs/tmaps/small_resnet_WS_PE16x16/L03_Conv2d_block2_conv1.json.gz \\
        --model small_resnet --dataflow WS --layer-idx 3 --pe-rows 16 --pe-cols 16 \\
        --out runs/library_v3/small_resnet_WS_PE16x16/L03_Conv2d_block2_conv1.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..fault_mapping.cooperand import cooperand_at
from ..fault_mapping.routing import Register
from ..profiling.tmap import TMap
from .golden_cache import LayerData
from .pass_resolver import PassMap
from .worker import _slice_for_pass, _tile_dims_for_pass

K_INDEX_SCHEMA_VERSION = "3"
PASS_COORDS_SCHEMA_VERSION = "4"
NO_K = int(np.iinfo(np.uint32).max)
_REGISTER = {"input": Register.INPUT, "weight": Register.WEIGHT,
             "partial_sum": Register.PSUM}


def k_index_for(dataflow: str, register: str, pe_r: int, pe_c: int, coords,
                pass_map: PassMap, pe_rows: int, pe_cols: int) -> int:
    """GEMM reduction index of the operand struck at ``coords``; NO_K for psum."""
    if register == "partial_sum":
        return NO_K
    if register not in ("input", "weight"):
        raise ValueError(f"unknown register {register!r}")
    if dataflow == "WS":
        return coords.k_tile * pe_rows + pe_r
    if dataflow == "IS":
        return coords.k_tile * pe_cols + pe_c
    if dataflow == "OS":
        k_local = coords.local_cycle - 2 - pe_r - pe_c
        if not 0 <= k_local < pass_map.k_chunk_size:
            raise ValueError(
                f"OS PE({pe_r},{pe_c}) local cycle {coords.local_cycle}: "
                f"k_local={k_local} outside [0, {pass_map.k_chunk_size})")
        return coords.k_tile * pass_map.k_chunk_size + k_local
    raise ValueError(f"unknown dataflow {dataflow!r}")


def annotate(table: pa.Table, pass_map: PassMap, dataflow: str,
             pe_rows: int, pe_cols: int) -> pa.Table:
    """``table`` with a ``k_index`` (uint32) column appended."""
    pe_r = table["PE_r"].to_numpy()
    pe_c = table["PE_c"].to_numpy()
    reg = table["register"].to_numpy(zero_copy_only=False)
    cyc = table["cycle"].to_numpy()
    k = np.empty(len(table), np.uint32)
    for i in range(len(table)):
        coords = pass_map.resolve(int(cyc[i]))
        k[i] = k_index_for(dataflow, str(reg[i]), int(pe_r[i]), int(pe_c[i]),
                           coords, pass_map, pe_rows, pe_cols)
    return table.append_column(pa.field("k_index", pa.uint32()), pa.array(k))


def annotate_v4(table: pa.Table, pass_map: PassMap, dataflow: str,
                pe_rows: int, pe_cols: int) -> pa.Table:
    """``k_index`` plus the pass coordinates of every row (library schema 4).

    ``k_tile`` and ``local_cycle`` let Stage 2 rebuild the partial sum an
    accumulator holds when it is struck. At local cycle t the psum register of
    PE(r, c) holds the partial of the streamed index s = t - 2 - r - c (WS: the
    GEMM row, IS: the output column, OS: the reduction index), summed over
    k = k_tile * k_chunk_size up to + r (WS), + c (IS) or + s (OS). These are
    coordinates, never values.
    """
    pe_r = table["PE_r"].to_numpy()
    pe_c = table["PE_c"].to_numpy()
    reg = table["register"].to_numpy(zero_copy_only=False)
    cyc = table["cycle"].to_numpy()
    k = np.empty(len(table), np.uint32)
    kt = np.empty(len(table), np.uint32)
    lc = np.empty(len(table), np.int32)
    for i in range(len(table)):
        coords = pass_map.resolve(int(cyc[i]))
        k[i] = k_index_for(dataflow, str(reg[i]), int(pe_r[i]), int(pe_c[i]),
                           coords, pass_map, pe_rows, pe_cols)
        kt[i] = coords.k_tile
        lc[i] = coords.local_cycle
    table = table.append_column(pa.field("k_index", pa.uint32()), pa.array(k))
    table = table.append_column(pa.field("k_tile", pa.uint32()), pa.array(kt))
    return table.append_column(pa.field("local_cycle", pa.int32()), pa.array(lc))


def check_psum_rows(table: pa.Table, layer: LayerData, pass_map: PassMap, dataflow: str,
                    rows: np.ndarray) -> dict:
    """The struck accumulator's one cell sits where the pass timing puts it.

    WS: tile row s, column pe_c. IS: row pe_r, tile column s. OS: (pe_r, pe_c).
    The offsets of the streamed index are counted, not only matched, so a
    timing convention one cycle off shows up as a single non-zero offset.
    """
    pe_r = table["PE_r"].to_numpy()
    pe_c = table["PE_c"].to_numpy()
    cyc = table["cycle"].to_numpy()
    masks = table["mask_coords"]
    offsets: dict = {}
    n_cells = n_bad = n_multi = 0
    first_bad = None
    for i in rows:
        i = int(i)
        cells = masks[i].as_py()
        if not cells:
            continue
        if len(cells) != 1:
            n_multi += 1
            first_bad = first_bad or {"row": i, "why": f"{len(cells)} cells"}
            continue
        coords = pass_map.resolve(int(cyc[i]))
        m_off, n_off = pass_map.tile_offset(coords)
        m, n = _gemm_cell(layer, cells[0]["c"], cells[0]["h"], cells[0]["w"])
        il, jl = m - m_off, n - n_off
        r, c = int(pe_r[i]), int(pe_c[i])
        s = coords.local_cycle - 2 - r - c
        if dataflow == "WS":
            ok, off = jl == c, il - s
        elif dataflow == "IS":
            ok, off = il == r, jl - s
        else:
            ok, off = (il, jl) == (r, c), 0
        offsets[int(off)] = offsets.get(int(off), 0) + 1
        n_cells += 1
        if not ok or off != 0:
            n_bad += 1
            first_bad = first_bad or {"row": i, "pe": [r, c], "local_cycle": coords.local_cycle,
                                      "cell_local": [il, jl], "s": s}
    return {"psum_cells_checked": n_cells, "mismatches": n_bad, "multi_cell_rows": n_multi,
            "streamed_index_offsets": offsets, "first_mismatch": first_bad,
            "pass": n_bad == 0 and n_multi == 0 and n_cells > 0}


def _gemm_cell(layer: LayerData, c: int, h: int, w: int) -> tuple[int, int]:
    """Feature-map (c, h, w) back to the GEMM cell (m, n), batch 0."""
    if layer.layer_type == "Linear":
        return 0, w
    cp = layer.conv_params
    w_out = (cp.W_in + 2 * cp.pad_w - cp.kW) // cp.stride_w + 1
    return h * w_out + w, c


def check_rows(table: pa.Table, layer: LayerData, pass_map: PassMap, dataflow: str,
               pe_rows: int, pe_cols: int, rows: np.ndarray) -> dict:
    """Co-operand from the pass tile vs. the one ``k_index`` addresses, per masked cell."""
    pe_r = table["PE_r"].to_numpy()
    pe_c = table["PE_c"].to_numpy()
    reg = table["register"].to_numpy(zero_copy_only=False)
    cyc = table["cycle"].to_numpy()
    kk = table["k_index"].to_numpy()
    masks = table["mask_coords"]
    n_rows = n_cells = n_bad = 0
    k_out_of_range = 0
    first_bad = None
    for i in rows:
        i = int(i)
        r = str(reg[i])
        if r == "partial_sum":
            if int(kk[i]) != NO_K:
                n_bad += 1
                first_bad = first_bad or {"row": i, "why": "psum row carries a k"}
            continue
        k = int(kk[i])
        if not 0 <= k < layer.K:
            k_out_of_range += 1
            first_bad = first_bad or {"row": i, "why": f"k={k} outside [0,{layer.K})"}
            continue
        cells = masks[i].as_py()
        if not cells:
            continue
        coords = pass_map.resolve(int(cyc[i]))
        tile = _tile_dims_for_pass(dataflow, pe_rows, pe_cols, pass_map, coords)
        A_sub, B_sub = _slice_for_pass(layer, dataflow, pe_rows, pe_cols, pass_map, coords)
        m_off, n_off = pass_map.tile_offset(coords)
        n_rows += 1
        for cell in cells:
            m, n = _gemm_cell(layer, cell["c"], cell["h"], cell["w"])
            co_tile = cooperand_at(dataflow, int(pe_r[i]), int(pe_c[i]), _REGISTER[r],
                                   coords.local_cycle, tile, (m - m_off, n - n_off),
                                   A_sub, B_sub)
            co_full = int(layer.B[k, n]) if r == "input" else int(layer.A[m, k])
            n_cells += 1
            if co_tile != co_full:
                n_bad += 1
                if first_bad is None:
                    first_bad = {"row": i, "register": r, "pe": [int(pe_r[i]), int(pe_c[i])],
                                 "cycle": int(cyc[i]), "k": k, "cell_mn": [m, n],
                                 "co_tile": int(co_tile), "co_full": co_full}
    return {"rows_checked": n_rows, "cells_checked": n_cells, "mismatches": n_bad,
            "k_out_of_range": k_out_of_range, "first_mismatch": first_bad,
            "pass": n_bad == 0 and k_out_of_range == 0 and n_cells > 0}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--library", type=Path, required=True, help="v2 per-layer parquet")
    ap.add_argument("--tmap", type=Path, required=True, help="T_map .json.gz of the layer")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataflow", required=True, choices=["WS", "IS", "OS"])
    ap.add_argument("--layer-idx", type=int, required=True)
    ap.add_argument("--pe-rows", type=int, required=True)
    ap.add_argument("--pe-cols", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True, help="v3 or v4 parquet to write")
    ap.add_argument("--schema", default="3", choices=["3", "4"],
                    help="4 adds k_tile and local_cycle to every row")
    ap.add_argument("--check-psum-rows", type=int, default=20000,
                    help="schema 4: accumulator rows checked against the pass timing (0 = all)")
    ap.add_argument("--check-rows", type=int, default=4000,
                    help="operand rows cross-checked against cooperand_at (0 = all)")
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--input-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261009)
    args = ap.parse_args(argv)

    t0 = time.time()
    src = pq.read_table(args.library)
    meta = src.schema.metadata or {}
    version = (meta.get(b"phase1_library_schema_version") or b"").decode()
    if version != "2":
        raise SystemExit(f"{args.library}: schema version {version!r}, expected '2'")
    pass_map = PassMap.from_tmap_meta(TMap.from_json(args.tmap).meta,
                                      dataflow=args.dataflow,
                                      pe_rows=args.pe_rows, pe_cols=args.pe_cols)
    if args.schema == "4":
        table = annotate_v4(src, pass_map, args.dataflow, args.pe_rows, args.pe_cols)
    else:
        table = annotate(src, pass_map, args.dataflow, args.pe_rows, args.pe_cols)

    layer = LayerData.from_model_layer(args.model, args.layer_idx,
                                       model_seed=args.model_seed,
                                       input_seed=args.input_seed)
    regs = table["register"].to_numpy(zero_copy_only=False)
    operand_rows = np.flatnonzero(regs != "partial_sum")
    psum_rows = np.flatnonzero(regs == "partial_sum")
    rng = np.random.default_rng(args.seed)
    if args.check_rows and len(operand_rows) > args.check_rows:
        chosen = rng.choice(operand_rows, size=args.check_rows, replace=False)
    else:
        chosen = operand_rows
    chosen = np.concatenate([np.sort(chosen), psum_rows[:200]])
    report = check_rows(table, layer, pass_map, args.dataflow,
                        args.pe_rows, args.pe_cols, chosen)
    psum_report = None
    if args.schema == "4":
        if args.check_psum_rows and len(psum_rows) > args.check_psum_rows:
            pick = np.sort(rng.choice(psum_rows, size=args.check_psum_rows, replace=False))
        else:
            pick = psum_rows
        psum_report = check_psum_rows(table, layer, pass_map, args.dataflow, pick)

    out_meta = dict(meta)
    out_meta[b"phase1_library_schema_version"] = (
        PASS_COORDS_SCHEMA_VERSION if args.schema == "4" else K_INDEX_SCHEMA_VERSION).encode()
    out_meta[b"phase1_k_chunk_size"] = str(pass_map.k_chunk_size).encode()
    out_meta[b"phase1_k_index_source"] = str(args.library).encode()
    out_meta[b"phase1_k_index_source_sha256"] = _sha256(args.library).encode()
    table = table.replace_schema_metadata(out_meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f".{args.out.name}.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(args.out)

    summary = {"library_v2": str(args.library), "library_v3": str(args.out),
               "rows": len(table), "operand_rows": int(len(operand_rows)),
               "layer_K": int(layer.K), "k_chunk_size": int(pass_map.k_chunk_size),
               "schema": args.schema, "check": report, "psum_check": psum_report,
               "seconds": round(time.time() - t0, 1)}
    args.out.with_suffix(".k_index.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    ok = report["pass"] and (psum_report is None or psum_report["pass"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
