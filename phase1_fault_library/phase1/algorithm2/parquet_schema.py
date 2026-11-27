"""Per-layer Parquet schema for the Phase 1 fault library.

Frozen pre-Gate 12 (proposal §3.1.2 contract). Adding columns is fine
(append at the end); renaming or reordering is a breaking change for
Phase 2 consumers.

Storage layout on disk:

    runs/library/<model>_<DF>_PE<r>x<c>/
        L<idx>_<type>_<name>.parquet                ← merged per-layer file
        L<idx>_<type>_<name>__shard{NNNN}.parquet   ← intermediate shards
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from .worker import ProcessTaskResult


# mask_coords element: (c, h, w) on the layer's pre-activation 3D feature
# map. Uniform across layer types: for Conv2d it's (c_out, h_out, w_out); for
# Linear it's (c=0, h=0, w=out_feature_idx). Phase 1 contract assumes batch=1,
# so the batch dimension is always 0 and is not stored — see worker._feature_map_mask.
_MASK_STRUCT = pa.struct([
    ("c", pa.uint16()),
    ("h", pa.uint16()),
    ("w", pa.uint16()),
])

LIBRARY_SCHEMA = pa.schema([
    pa.field("dataflow",      pa.string()),
    pa.field("model",         pa.string()),
    pa.field("layer_idx",     pa.uint16()),
    pa.field("layer_name",    pa.string()),
    pa.field("layer_type",    pa.string()),
    pa.field("PE_r",          pa.uint16()),
    pa.field("PE_c",          pa.uint16()),
    pa.field("register",      pa.string()),
    pa.field("cycle",         pa.uint32()),
    pa.field("mask_coords",   pa.list_(_MASK_STRUCT)),
    pa.field("n_corrupted",   pa.uint32()),
    pa.field("pattern_shape", pa.string()),
    # SEU-INJ-SPEC-2.1 R30 (D2 option (a)). Exposure weight of this entry, in
    # cycles. Enumeration stays on T_map.active — under persistence a strike at
    # an idle cycle collapses onto the next active cycle, so the set of distinct
    # supports is unchanged — but the PROBABILITY weight is not: an entry at
    # active cycle t_k stands for the whole hold-interval gap it absorbs. 1 for
    # every streaming class; gap-valued for WS weight, IS input and OS psum.
    # Consumers MUST sum this column instead of counting distinct cycles (R29.2).
    pa.field("residency_cycles", pa.uint32()),
])


# Schema version embedded in Parquet KV-metadata so old readers fail loud.
# v2 (2026-08-09): adds residency_cycles. Phase 2 refuses v1 outright — a v1
# file was produced by the SET-idiom injector and its held-class masks are wrong,
# so a compatibility shim would silently mix pre- and post-fix entries (R30).
LIBRARY_SCHEMA_VERSION = "2"


def row_to_arrow(
    result: ProcessTaskResult,
    *,
    dataflow: str,
    model: str,
    layer_idx: int,
    layer_name: str,
    layer_type: str,
    residency_cycles: int,
) -> dict:
    """Convert one worker result + layer metadata to a single Parquet row dict
    matching `LIBRARY_SCHEMA`.

    ``residency_cycles`` comes from
    :func:`phase1.algorithm2.tasks.residency_cycles_for_pe` — it is a property
    of the (PE, register, cycle) schedule, not of the simulation, so it is
    supplied by the caller rather than derived here.
    """
    if residency_cycles < 1:
        raise ValueError(
            f"residency_cycles must be >= 1, got {residency_cycles} for "
            f"PE({result.pe_r},{result.pe_c}) {result.register_name} "
            f"cycle={result.cycle}"
        )
    return {
        "residency_cycles": int(residency_cycles),
        "dataflow":      dataflow,
        "model":         model,
        "layer_idx":     layer_idx,
        "layer_name":    layer_name,
        "layer_type":    layer_type,
        "PE_r":          result.pe_r,
        "PE_c":          result.pe_c,
        "register":      result.register_name,
        "cycle":         result.cycle,
        "mask_coords":   [{"c": c, "h": h, "w": w}
                          for (c, h, w) in result.mask_coords],
        "n_corrupted":   result.n_corrupted,
        "pattern_shape": result.pattern_shape,
    }


def write_shard(rows: Iterable[dict], path: Path,
                generator: str = "rtl") -> None:
    """Write a list of row dicts to one Parquet file.

    Compression: zstd level 3 (a balance between speed and ratio; cuts the
    fault-library size ~3x vs uncompressed without slowing reads much).

    `generator` records which engine produced the masks — "rtl" (simulated) or
    "analytical" (computed from R31). It is KV metadata, NOT a schema column:
    the column set and LIBRARY_SCHEMA_VERSION are unchanged, so every Phase-2
    reader is untouched. Provenance has to travel with the file rather than the
    directory name, because a merged library can only be trusted as far as its
    weakest shard, and a directory can be renamed.
    """
    if generator not in ("rtl", "analytical"):
        raise ValueError(f"unknown generator {generator!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_list = list(rows)
    if not rows_list:
        # Empty shard still gets a valid Parquet file so the merge step's
        # `glob('*__shard*.parquet')` sees a deterministic skeleton.
        table = pa.Table.from_pylist([], schema=LIBRARY_SCHEMA)
    else:
        table = pa.Table.from_pylist(rows_list, schema=LIBRARY_SCHEMA)
    table = table.replace_schema_metadata({
        "phase1_library_schema_version": LIBRARY_SCHEMA_VERSION,
        "phase1_library_generator": generator,
    })
    pq.write_table(table, path, compression="zstd")


def read_parquet(path: Path) -> pa.Table:
    """Load a per-layer (or per-shard) Parquet for inspection / merging."""
    return pq.read_table(path)
