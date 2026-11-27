"""Library schema 5: every row's mask is the set its upset can reach, for any data.

Schemas 2 to 4 store the cells that changed when the library was built (RTL) or,
equivalently, the routing set filtered by the co-operands of the build stimulus
(R31, ``analytical_tile_mask``). That stimulus is an INT forward of one random
input, so from the second layer on the activations carry ReLU zeros, and a
weight-register strike whose co-operand is such a zero was recorded as not
reaching the cell. On other data it does. Schema 5 replaces ``mask_coords`` by

    { cell in predict_tile_mask(row) : the co-operand is not structurally zero }

where structurally zero means a weight-register strike meeting the zero padding
of a convolution, which is zero for every input. The routing set does not depend
on data, so a judge that reads schema 5 covers every input, not only the build
stimulus. ``n_corrupted`` and ``pattern_shape`` follow the new mask; every other
column, ``residency_cycles``, ``k_index`` and the pass coordinates included, is
unchanged, because none of them depends on the mask.

Built-in checks, each fatal:
  * the new mask contains the old one, on every row;
  * on ``--check-rows`` sampled rows, the new mask filtered by the build
    stimulus's co-operands (``cooperand_at``) equals the old mask, so zero
    co-operands of the stimulus are the only difference.

    python -m phase1.algorithm2.routing_masks --library <v4>/L01_*.parquet \\
        --tmap runs/tmaps/<map>/L01_*.json.gz --model lenet5 --dataflow IS \\
        --layer-idx 1 --pe-rows 8 --pe-cols 8 --out <v5>/L01_*.parquet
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

from ..fault_mapping import classify_pattern, predict_tile_mask
from ..fault_mapping.cooperand import cooperand_at
from ..fault_mapping.routing import Register
from ..profiling.tmap import TMap
from .golden_cache import LayerData
from .pass_resolver import PassMap
from .worker import _PATTERN_NAMES, _slice_for_pass, _tile_dims_for_pass

ROUTING_SCHEMA_VERSION = "5"
_REGISTER = {"input": Register.INPUT, "weight": Register.WEIGHT, "partial_sum": Register.PSUM}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Geometry:
    """GEMM (m, n) <-> feature-map (c, h, w) of one layer, batch 1."""

    def __init__(self, layer: LayerData):
        self.M, self.N, self.conv = layer.M, layer.N, layer.layer_type == "Conv2d"
        if self.conv:
            cp = layer.conv_params
            self.cp = cp
            self.H_out, self.W_out = cp.H_out, cp.W_out
            if layer.M != self.H_out * self.W_out:
                raise ValueError(f"layer {layer.layer_name}: batch must be 1 (M={layer.M})")

    def key(self, m: int, n: int) -> int:
        """Flat (c, h, w) index, the order the schema sorts coordinates in."""
        return n * self.M + m if self.conv else n

    def padded(self, m: int, k: int) -> bool:
        """The im2col entry (m, k) of a convolution lies in its zero padding."""
        cp = self.cp
        ki, kj = (k // cp.kW) % cp.kH, k % cp.kW
        h, w = m // self.W_out, m % self.W_out
        r = h * cp.stride_h - cp.pad_h + ki
        c = w * cp.stride_w - cp.pad_w + kj
        return not (0 <= r < cp.H_in and 0 <= c < cp.W_in)


def routing_masks(table: pa.Table, layer: LayerData, pass_map: PassMap, dataflow: str,
                  pe_rows: int, pe_cols: int):
    """New mask keys per row (sorted lists), pattern names, and per-row counts."""
    geo = Geometry(layer)
    pe_r = table["PE_r"].to_numpy().astype(np.int64)
    pe_c = table["PE_c"].to_numpy().astype(np.int64)
    regs = table["register"].to_numpy(zero_copy_only=False)
    cyc = table["cycle"].to_numpy().astype(np.int64)
    kidx = table["k_index"].to_numpy().astype(np.int64)
    cache: dict = {}
    masks, shapes, n_padded = [], [], np.zeros(len(table), np.int64)
    for i in range(len(table)):
        reg = _REGISTER[str(regs[i])]
        coords = pass_map.resolve(int(cyc[i]))
        tile = _tile_dims_for_pass(dataflow, pe_rows, pe_cols, pass_map, coords)
        ck = (int(pe_r[i]), int(pe_c[i]), reg, coords.local_cycle, tile)
        pred = cache.get(ck)
        if pred is None:
            pred = cache[ck] = tuple(sorted(predict_tile_mask(dataflow, int(pe_r[i]), int(pe_c[i]),
                                                              reg, coords.local_cycle, tile)))
        m_off, n_off = pass_map.tile_offset(coords)
        gemm = [(a + m_off, b + n_off) for a, b in pred
                if a + m_off < geo.M and b + n_off < geo.N]
        if reg == Register.WEIGHT and geo.conv:
            keep = [(m, n) for m, n in gemm if not geo.padded(m, int(kidx[i]))]
            n_padded[i] = len(gemm) - len(keep)
            gemm = keep
        masks.append(np.array(sorted(geo.key(m, n) for m, n in gemm), np.int64))
        shapes.append(_PATTERN_NAMES[classify_pattern(set(gemm))])
    return masks, shapes, n_padded, geo


def _old_keys(table: pa.Table, geo: Geometry) -> list:
    mc = table["mask_coords"].combine_chunks()
    offs = mc.offsets.to_numpy().astype(np.int64)
    offs = offs - offs[0]
    v = mc.flatten()
    c = v.field("c").to_numpy().astype(np.int64)
    h = v.field("h").to_numpy().astype(np.int64)
    w = v.field("w").to_numpy().astype(np.int64)
    keys = c * geo.M + h * geo.W_out + w if geo.conv else w
    return [keys[offs[i]:offs[i + 1]] for i in range(len(table))]


def check_against_stimulus(table, layer, pass_map, dataflow, pe_rows, pe_cols, rows, masks,
                           old, geo) -> dict:
    """New mask filtered by the build stimulus's co-operands == old mask (R31)."""
    pe_r = table["PE_r"].to_numpy()
    pe_c = table["PE_c"].to_numpy()
    regs = table["register"].to_numpy(zero_copy_only=False)
    cyc = table["cycle"].to_numpy()
    bad, first = 0, None
    for i in rows:
        i = int(i)
        reg = _REGISTER[str(regs[i])]
        coords = pass_map.resolve(int(cyc[i]))
        tile = _tile_dims_for_pass(dataflow, pe_rows, pe_cols, pass_map, coords)
        A_sub, B_sub = _slice_for_pass(layer, dataflow, pe_rows, pe_cols, pass_map, coords)
        m_off, n_off = pass_map.tile_offset(coords)
        kept = []
        for key in masks[i]:
            if reg == Register.PSUM:
                kept.append(key)
                continue
            if geo.conv:
                n, m = divmod(key, geo.M)
            else:
                n, m = key, 0
            co = cooperand_at(dataflow, int(pe_r[i]), int(pe_c[i]), reg, coords.local_cycle,
                              tile, (m - m_off, n - n_off), A_sub, B_sub)
            if co != 0:
                kept.append(key)
        if kept != sorted(old[i].tolist()):
            bad += 1
            first = first or {"row": i, "register": str(regs[i]), "filtered": kept[:20],
                              "old": sorted(old[i].tolist())[:20]}
    return {"rows": int(len(rows)), "mismatches": bad, "first": first, "pass": bad == 0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--library", type=Path, required=True, help="schema-4 per-layer parquet")
    ap.add_argument("--tmap", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataflow", required=True, choices=["WS", "IS", "OS"])
    ap.add_argument("--layer-idx", type=int, required=True)
    ap.add_argument("--pe-rows", type=int, required=True)
    ap.add_argument("--pe-cols", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-rows", type=int, default=3000)
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--input-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261014)
    a = ap.parse_args(argv)

    t0 = time.time()
    src = pq.read_table(a.library)
    meta = dict(src.schema.metadata or {})
    version = (meta.get(b"phase1_library_schema_version") or b"").decode()
    if version != "4":
        raise SystemExit(f"{a.library}: schema version {version!r}, expected '4'")
    pass_map = PassMap.from_tmap_meta(TMap.from_json(a.tmap).meta, dataflow=a.dataflow,
                                      pe_rows=a.pe_rows, pe_cols=a.pe_cols)
    layer = LayerData.from_model_layer(a.model, a.layer_idx, model_seed=a.model_seed,
                                       input_seed=a.input_seed)
    masks, shapes, n_padded, geo = routing_masks(src, layer, pass_map, a.dataflow,
                                                 a.pe_rows, a.pe_cols)
    old = _old_keys(src, geo)
    regs = src["register"].to_numpy(zero_copy_only=False)
    lengths = np.array([m.size for m in masks], np.int64)
    old_len = np.array([o.size for o in old], np.int64)
    flat = np.concatenate(masks) if masks else np.zeros(0, np.int64)
    span = int(geo.M) * int(geo.N) + 1
    new_g = np.repeat(np.arange(len(src)), lengths) * span + flat
    old_g = np.repeat(np.arange(len(src)), old_len) * span + (np.concatenate(old) if old else flat[:0])
    lost = np.flatnonzero(~np.isin(old_g, new_g))
    if lost.size:
        rows_lost = np.unique(old_g[lost] // span)
        raise SystemExit(f"{a.library}: {rows_lost.size} rows lose cells, first {rows_lost[:5].tolist()}")
    rng = np.random.default_rng([a.seed, a.layer_idx])
    pick = (np.sort(rng.choice(len(src), size=a.check_rows, replace=False))
            if 0 < a.check_rows < len(src) else np.arange(len(src)))
    check = check_against_stimulus(src, layer, pass_map, a.dataflow, a.pe_rows, a.pe_cols,
                                   pick, masks, old, geo)

    if geo.conv:
        rem = flat % geo.M
        chw = np.stack([flat // geo.M, rem // geo.W_out, rem % geo.W_out], 1)
    else:
        chw = np.stack([np.zeros_like(flat), np.zeros_like(flat), flat], 1)
    coords = pa.StructArray.from_arrays(
        [pa.array(chw[:, 0], pa.uint16()), pa.array(chw[:, 1], pa.uint16()),
         pa.array(chw[:, 2], pa.uint16())], names=["c", "h", "w"])
    offsets = pa.array(np.r_[0, np.cumsum(lengths)].astype(np.int32))
    mask_col = pa.ListArray.from_arrays(offsets, coords)
    table = src
    for name, col in (("mask_coords", mask_col),
                      ("n_corrupted", pa.array(lengths, pa.uint32())),
                      ("pattern_shape", pa.array(shapes, pa.string()))):
        j = table.schema.get_field_index(name)
        table = table.set_column(j, table.schema.field(name), col)
    meta[b"phase1_library_schema_version"] = ROUTING_SCHEMA_VERSION.encode()
    meta[b"phase1_mask_source"] = b"routing"
    meta[b"phase1_routing_source"] = str(a.library).encode()
    meta[b"phase1_routing_source_sha256"] = _sha256(a.library).encode()
    table = table.replace_schema_metadata(meta)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(f".{a.out.name}.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(a.out)

    by_reg = {}
    for r in ("input", "weight", "partial_sum"):
        sel = regs == r
        by_reg[r] = {"rows": int(sel.sum()), "rows_grown": int((lengths[sel] > old_len[sel]).sum()),
                     "cells_old": int(old_len[sel].sum()), "cells_new": int(lengths[sel].sum()),
                     "empty_old": int((old_len[sel] == 0).sum()),
                     "empty_new": int((lengths[sel] == 0).sum()),
                     "padding_dropped": int(n_padded[sel].sum())}
    summary = {"library_v4": str(a.library), "library_v5": str(a.out), "rows": len(table),
               "by_register": by_reg, "stimulus_check": check,
               "seconds": round(time.time() - t0, 1)}
    a.out.with_suffix(".routing.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0 if check["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
