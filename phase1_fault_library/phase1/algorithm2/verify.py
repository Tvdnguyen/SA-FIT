"""CLI — Gate 12 acceptance verifier for a merged per-layer Parquet.

Checks (all of these must hold for Gate 12 to be considered "closed"):

  1. File exists and is a valid Parquet.
  2. Schema matches `LIBRARY_SCHEMA` exactly (modulo KV-metadata).
  3. Row count > 0 and equals `len(enumerate_tasks(T_map))` (no missing or
     extra tasks unless --expected-rows is overridden).
  4. Every row: `n_corrupted == len(mask_coords)`,
     `pattern_shape ∈ {single, row_group, column_group, diagonal, empty}`,
     `register ∈ {input, weight, partial_sum}`,
     pattern_shape ↔ n_corrupted consistent (single ⇔ n=1, empty ⇔ n=0).
  5. `(PE_r, PE_c, register, cycle)` is unique across the whole Parquet.
  6. Layer metadata columns are constant across rows (single layer per file).
  7. (optional, --tmap) cycles in the Parquet are a SUBSET of the T_map's
     `active` cycles.
  8. (optional, --tmap) every (c, h, w) in mask_coords lies within the
     layer's pre-activation feature-map bounds (Conv: c<C_out, h<H_out,
     w<W_out; Linear: c=0, h=0, w<out_features). Catches a regression that
     would otherwise only surface at Phase 2 build_mask_tensor time.
  9. (schema v2) `residency_cycles` present, >= 1, exactly 1 on every
     streaming-class row, and equal to the value recomputed from the T_map +
     pass schedule (R29.1 closure).
 10. (optional, --tmap) R31 bit-independence proof obligation, both halves:
     containment (stored mask ⊆ analytical prediction) on every sampled row,
     and drop-only-at-zero — every predicted cell absent from the stored mask
     must have a co-operand of exactly 0, re-derived from the stimulus. This
     is what licenses Phase 2 to reuse one MSB-derived mask across all eight
     bit tiers; it is a proof obligation, not a heuristic, so a single
     counter-example fails the file.

Exit codes: 0 = all checks pass, otherwise non-zero with a diagnostic.

Usage:
  python -m phase1.algorithm2.verify \
      --parquet runs/library/lenet5_WS_PE8x8/L00_Conv2d_0.parquet \
      --tmap    runs/tmaps/lenet5_WS_PE8x8/L00_Conv2d_0.json.gz \
      [--expected-rows N]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..profiling.tmap import TMap
from .parquet_schema import LIBRARY_SCHEMA, LIBRARY_SCHEMA_VERSION
from .pass_resolver import PassMap
from .tasks import (
    HELD_REGISTER,
    REGISTER_NAMES,
    enumerate_tasks,
    residency_cycles_for_pe,
)


_VALID_PATTERNS = {"single", "row_group", "column_group", "diagonal", "empty"}
_VALID_REGISTERS = {"input", "weight", "partial_sum"}


def _build_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parquet", type=Path, required=True,
                    help="path to the merged per-layer Parquet")
    ap.add_argument("--tmap", type=Path, default=None,
                    help="optional T_map .json.gz used as the row-count "
                         "ground truth")
    ap.add_argument("--expected-rows", type=int, default=None,
                    help="override the expected row count (defaults to "
                         "len(enumerate_tasks(tmap)) if --tmap is given)")
    ap.add_argument("--pe-rows", type=int, default=8,
                    help="PE array rows — needed to rebuild the pass schedule "
                         "for the residency closure check (#9)")
    ap.add_argument("--pe-cols", type=int, default=8,
                    help="PE array columns (see --pe-rows)")
    ap.add_argument("--quiet", action="store_true",
                    help="only print failures + final OK/FAIL line")
    ap.add_argument("--r31-samples", type=int, default=1000,
                    help="R31 (check #10): strict-subset rows to prove per "
                         "register stratum (spec minimum 1000; 0 disables)")
    ap.add_argument("--r31-max-scan", type=int, default=0,
                    help="stop scanning after this many rows even if the "
                         "quota is unmet (0 = scan every row)")
    ap.add_argument("--r31-seed", type=int, default=0,
                    help="seed for the stratified row shuffle")
    ap.add_argument("--r31-report", type=Path, default=None,
                    help="for analytically generated files: the passing "
                         "compare_libraries report that discharges R31 "
                         "instead of the (circular) check #10")
    ap.add_argument("--model-seed", type=int, default=0,
                    help="stimulus seed used by the campaign — R31 must "
                         "rebuild the SAME operands or its zeros are fiction")
    ap.add_argument("--input-seed", type=int, default=0,
                    help="see --model-seed")
    return ap


def _check_r31(cols, mask_col, n_rows: int, args) -> tuple[list[str], list[str]]:
    """R31 — discharge both halves of the bit-independence lemma.

    Returns (failures, notes). Imports are local because rebuilding the layer
    pulls in torch, which the other nine checks do not need.

    The tile geometry and operand slicing are taken from `worker.py`, the same
    code the campaign ran. Re-deriving them here would let the check agree with
    a wrong verifier instead of with the producer.
    """
    import numpy as np

    from ..fault_mapping import predict_tile_mask, tile_mask_to_layer_gemm_mask
    from ..fault_mapping.cooperand import CooperandUndefined, cooperand_at
    from ..fault_mapping.routing import Register
    from .golden_cache import LayerData
    from .worker import _slice_for_pass, _tile_dims_for_pass

    failures: list[str] = []
    notes: list[str] = []

    dataflow = cols["dataflow"][0]
    model_name = cols["model"][0]
    layer_idx = cols["layer_idx"][0]
    reg_by_name = {name: reg for reg, name in REGISTER_NAMES.items()}

    tmap = TMap.from_json(args.tmap)
    pass_map = PassMap.from_tmap_meta(
        tmap.meta, dataflow=dataflow,
        pe_rows=args.pe_rows, pe_cols=args.pe_cols,
    )
    layer = LayerData.from_model_layer(
        model_name, layer_idx,
        model_seed=args.model_seed, input_seed=args.input_seed,
    )

    # Inverse of the forward FM mapping in worker._feature_map_mask. Phase 1 is
    # batch=1 by contract (the worker raises otherwise), so n_batch is 0 and m
    # indexes (h, w) alone.
    if layer.layer_type == "Conv2d":
        if layer.conv_params is None:
            return ["R31: Conv2d layer carries no ConvParams"], notes
        H_out, W_out = layer.conv_params.H_out, layer.conv_params.W_out

        def fm_of(m: int, n: int) -> tuple[int, int, int]:
            rem = m % (H_out * W_out)
            return (n, rem // W_out, rem % W_out)
    elif layer.layer_type == "Linear":
        def fm_of(_m: int, n: int) -> tuple[int, int, int]:
            return (0, 0, n)
    else:
        return [f"R31: unsupported layer_type {layer.layer_type!r}"], notes

    order = np.random.default_rng(args.r31_seed).permutation(n_rows)
    quota = args.r31_samples
    # Hoisted: rebuilding this set per row is O(rows^2) once a stratum fills,
    # which on a 2 M-row production file never finishes.
    strata = set(cols["register"])
    proved: Counter[str] = Counter()      # strict-subset rows fully proved
    exact:  Counter[str] = Counter()      # rows where empirical == predicted
    zeros_checked = 0
    scanned = 0

    for idx in order:
        i = int(idx)
        if args.r31_max_scan and scanned >= args.r31_max_scan:
            break
        reg_name = cols["register"][i]
        if proved[reg_name] >= quota:
            if all(proved[r] >= quota for r in strata):
                break
            continue
        scanned += 1

        register = reg_by_name[reg_name]
        cycle = cols["cycle"][i]
        pe_r, pe_c = cols["PE_r"][i], cols["PE_c"][i]

        coords = pass_map.resolve(cycle)
        tile = _tile_dims_for_pass(dataflow, args.pe_rows, args.pe_cols,
                                   pass_map, coords)
        predicted_tile = predict_tile_mask(
            dataflow, pe_r, pe_c, register, coords.local_cycle, tile)
        if not predicted_tile:
            continue

        m_off, n_off = pass_map.tile_offset(coords)
        # fm cell -> the tile-local cells that produce it (a bijection on the
        # real extent, but kept as a list so a future batch>1 layout cannot
        # silently drop one).
        fm_to_tile: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
        for (ti, tj) in predicted_tile:
            m, n = ti + m_off, tj + n_off
            if not (0 <= m < layer.M and 0 <= n < layer.N):
                continue                       # SA pad region, not a real cell
            fm_to_tile.setdefault(fm_of(m, n), []).append((ti, tj))
        if not fm_to_tile:
            continue

        # One row at a time: the full column does not fit in RAM as Python
        # objects once the held classes carry groups (see check #4's note).
        stored = {(c["c"], c["h"], c["w"])
                  for c in mask_col[i].as_py()}

        # --- R31.1 containment ---------------------------------------------
        escaped = stored - set(fm_to_tile)
        if escaped:
            failures.append(
                f"R31.1 containment violated at row {i}: "
                f"{dataflow} PE({pe_r},{pe_c}) {reg_name} cycle={cycle} — "
                f"{len(escaped)} stored cells are outside the analytical "
                f"prediction, e.g. {sorted(escaped)[:3]}. The library claims a "
                f"corruption the routing model says is unreachable."
            )
            break

        dropped = set(fm_to_tile) - stored
        if not dropped:
            exact[reg_name] += 1
            continue

        # --- R31.2 drop-only-at-zero ---------------------------------------
        A_sub, B_sub = _slice_for_pass(
            layer, dataflow, args.pe_rows, args.pe_cols, pass_map, coords)
        for cell in sorted(dropped):
            for tcell in fm_to_tile[cell]:
                try:
                    co = cooperand_at(dataflow, pe_r, pe_c, register,
                                      coords.local_cycle, tile, tcell,
                                      A_sub, B_sub)
                except CooperandUndefined as exc:
                    failures.append(
                        f"R31.2 at row {i}: {dataflow} PE({pe_r},{pe_c}) "
                        f"{reg_name} cycle={cycle} — predicted cell {tcell} has "
                        f"no co-operand ({exc}). routing.py and cooperand.py "
                        f"disagree about the fan-out."
                    )
                    break
                if co is None:
                    failures.append(
                        f"R31.2 at row {i}: {dataflow} PE({pe_r},{pe_c}) "
                        f"partial_sum cycle={cycle} — FM cell {cell} was "
                        f"predicted but not recorded. Accumulator corruption is "
                        f"additive; no operand can mask it, so this falsifies "
                        f"the bit-independence lemma."
                    )
                    break
                if co != 0:
                    failures.append(
                        f"R31.2 at row {i}: {dataflow} PE({pe_r},{pe_c}) "
                        f"{reg_name} cycle={cycle} — FM cell {cell} "
                        f"(tile {tcell}) dropped out of the empirical diff but "
                        f"its co-operand is {co} != 0. An XOR flip against a "
                        f"non-zero factor cannot cancel in exact INT32, so the "
                        f"mask is NOT bit-independent and Phase 2 may not reuse "
                        f"it across bit tiers. STOP the campaign."
                    )
                    break
                zeros_checked += 1
            if failures:
                break
        if failures:
            break
        proved[reg_name] += 1

    for reg_name in sorted(strata):
        got = proved[reg_name]
        notes.append(
            f"R31 {reg_name}: {got} strict-subset rows proved "
            f"({exact[reg_name]} rows were exact matches, nothing to excuse)"
        )
        if got < quota and args.r31_max_scan and scanned >= args.r31_max_scan:
            notes.append(
                f"R31 {reg_name}: quota {quota} unmet — scan cap "
                f"{args.r31_max_scan} hit first"
            )
    notes.append(f"R31: {zeros_checked} dropped cells re-derived, all zero "
                 f"({scanned} rows scanned)")
    return failures, notes


def _log(msg: str, quiet: bool, ok: bool = True) -> None:
    if not quiet or not ok:
        prefix = "[ok]" if ok else "[FAIL]"
        print(f"{prefix} {msg}")


def main(argv: list[str] | None = None) -> int:
    args = _build_args().parse_args(argv)
    failures: list[str] = []

    # ---- 1. file existence & valid parquet ---------------------------------
    if not args.parquet.exists():
        print(f"[FAIL] Parquet not found: {args.parquet}", file=sys.stderr)
        return 2
    try:
        table = pq.read_table(args.parquet)
    except Exception as e:
        print(f"[FAIL] cannot read parquet ({e}): {args.parquet}",
              file=sys.stderr)
        return 2
    _log(f"opened {args.parquet} (rows={table.num_rows})", args.quiet)

    # ---- 2. schema match ---------------------------------------------------
    if table.schema.remove_metadata() != LIBRARY_SCHEMA.remove_metadata():
        failures.append(
            f"schema mismatch\n"
            f"  got:      {table.schema}\n"
            f"  expected: {LIBRARY_SCHEMA}"
        )
    else:
        _log("schema matches LIBRARY_SCHEMA", args.quiet)
    # version metadata
    md = table.schema.metadata or {}
    version = md.get(b"phase1_library_schema_version")
    if version is None:
        failures.append("missing schema version in Parquet KV-metadata")
    elif version.decode() != LIBRARY_SCHEMA_VERSION:
        failures.append(
            f"schema version mismatch: got {version!r}, "
            f"expected '{LIBRARY_SCHEMA_VERSION}'"
        )
    else:
        _log(f"schema version = {LIBRARY_SCHEMA_VERSION}", args.quiet)

    # ---- 3. row count vs T_map --------------------------------------------
    expected = args.expected_rows
    if expected is None and args.tmap is not None:
        if not args.tmap.exists():
            failures.append(f"T_map not found: {args.tmap}")
        else:
            tmap = TMap.from_json(args.tmap)
            expected = len(enumerate_tasks(tmap))
    if expected is not None:
        if table.num_rows != expected:
            failures.append(
                f"row count {table.num_rows} != expected {expected} "
                f"(missing {expected - table.num_rows} tasks)"
            )
        else:
            _log(f"row count {table.num_rows} == |enumerate_tasks(T_map)|",
                 args.quiet)
    else:
        _log("row count check skipped (no --tmap and no --expected-rows)",
             args.quiet)

    # ---- 4. row-level invariants ------------------------------------------
    # NOT table.to_pydict(): that boxes every coordinate into a Python dict.
    # Post-fix a held-operand row carries a whole group, so TrafficSignNet
    # L00 WS is ~217 M coordinates -> ~58 GB of dicts, and the verifier would
    # OOM before it checked anything. Scalars go to Python (cheap, one object
    # per row); mask_coords stays in Arrow and is touched columnwise, or one
    # row at a time in check #10.
    n_rows = table.num_rows
    cols = {
        name: table.column(name).to_pylist()
        for name in table.schema.names if name != "mask_coords"
    }
    mask_col = table.column("mask_coords")
    mask_len = pc.list_value_length(mask_col).to_numpy(zero_copy_only=False)

    bad_n_corrupted: list[int] = []
    bad_pattern:     list[int] = []
    bad_register:    list[int] = []
    bad_semantic:    list[int] = []         # pattern_shape ↔ n_corrupted
    pattern_counts: Counter[str] = Counter()
    register_counts: Counter[str] = Counter()

    for i in range(n_rows):
        n_corr = cols["n_corrupted"][i]
        if n_corr != mask_len[i]:
            bad_n_corrupted.append(i)
        ps = cols["pattern_shape"][i]
        if ps not in _VALID_PATTERNS:
            bad_pattern.append(i)
        # Semantic consistency: pattern_shape claims must agree with n_corrupted.
        if (ps == "single" and n_corr != 1) or (ps == "empty" and n_corr != 0):
            bad_semantic.append(i)
        pattern_counts[ps] += 1
        reg = cols["register"][i]
        if reg not in _VALID_REGISTERS:
            bad_register.append(i)
        register_counts[reg] += 1

    if bad_n_corrupted:
        failures.append(
            f"{len(bad_n_corrupted)} rows have n_corrupted != len(mask_coords), "
            f"e.g. row {bad_n_corrupted[0]}"
        )
    else:
        _log("n_corrupted == len(mask_coords) on every row", args.quiet)
    if bad_pattern:
        failures.append(
            f"{len(bad_pattern)} rows have invalid pattern_shape, "
            f"e.g. row {bad_pattern[0]} = {cols['pattern_shape'][bad_pattern[0]]}"
        )
    else:
        _log(f"pattern_shape valid on every row "
             f"({dict(pattern_counts)})", args.quiet)
    if bad_semantic:
        bad_i = bad_semantic[0]
        failures.append(
            f"{len(bad_semantic)} rows have pattern_shape↔n_corrupted "
            f"inconsistency (single must have n=1, empty must have n=0), "
            f"e.g. row {bad_i} ps={cols['pattern_shape'][bad_i]!r} "
            f"n={cols['n_corrupted'][bad_i]}"
        )
    else:
        _log("pattern_shape ↔ n_corrupted consistent on every row", args.quiet)
    if bad_register:
        failures.append(
            f"{len(bad_register)} rows have invalid register, "
            f"e.g. row {bad_register[0]} = {cols['register'][bad_register[0]]}"
        )
    else:
        _log(f"register valid on every row ({dict(register_counts)})",
             args.quiet)

    # ---- 5. (PE_r, PE_c, register, cycle) uniqueness ----------------------
    keys = list(zip(cols["PE_r"], cols["PE_c"],
                    cols["register"], cols["cycle"]))
    n_unique = len(set(keys))
    if n_unique != len(keys):
        failures.append(
            f"duplicate (PE_r, PE_c, register, cycle) keys: "
            f"{len(keys) - n_unique} duplicates out of {len(keys)}"
        )
    else:
        _log(f"all {len(keys)} (PE_r, PE_c, register, cycle) tuples unique",
             args.quiet)

    # ---- 6. layer metadata constant ---------------------------------------
    for k in ("dataflow", "model", "layer_idx", "layer_name", "layer_type"):
        unique_vals = set(cols[k])
        if len(unique_vals) != 1:
            failures.append(
                f"column {k} not constant across rows: {sorted(unique_vals)}"
            )
    if not any(f.startswith("column ") for f in failures):
        _log("layer metadata (dataflow/model/layer_idx/name/type) "
             "constant across rows", args.quiet)

    # ---- 7. cycles subset of T_map.active -----------------------------------
    # Every task injects at a genuine MAC cycle, so EVERY Parquet cycle must be
    # a T_map active cycle for its PE. This survives the persistence correction
    # unchanged (SEU-INJ-SPEC-2.1 R30.1): under D2 option (a) a strike at an
    # idle cycle collapses onto the next active cycle, so enumeration still sits
    # on T_map.active and only the per-entry WEIGHT changes (check #9).
    if args.tmap is not None and args.tmap.exists():
        tmap = TMap.from_json(args.tmap)
        tmap_cycles_by_pe: dict[tuple[int, int], set[int]] = {
            pe: set(cs) for pe, cs in tmap.active.items()
        }
        misses = 0
        first_miss = None
        for i in range(n_rows):
            pe = (cols["PE_r"][i], cols["PE_c"][i])
            c = cols["cycle"][i]
            reg = cols["register"][i]
            if c in tmap_cycles_by_pe.get(pe, set()):
                continue
            misses += 1
            if first_miss is None:
                first_miss = (pe, c, reg)
        if misses:
            failures.append(
                f"{misses} Parquet rows reference cycles not in "
                f"T_map.active[PE]; first: "
                f"PE={first_miss[0]} register={first_miss[2]} cycle={first_miss[1]}"
            )
        else:
            _log("all Parquet cycles ∈ T_map.active[PE]", args.quiet)

    # ---- 8. mask_coords lie within layer feature-map bounds ----------------
    # Requires --tmap so we know the layer's pre-activation shape. Catches a
    # producer regression that would otherwise only blow up at Phase 2
    # build_mask_tensor time (out-of-bounds IndexError).
    if args.tmap is not None and args.tmap.exists():
        tmap = TMap.from_json(args.tmap)
        out_shape = tmap.meta.get("out_shape")
        layer_type = tmap.meta.get("layer_type")
        if out_shape is None or layer_type is None:
            _log("FM bounds check skipped (T_map missing out_shape/layer_type)",
                 args.quiet)
        else:
            # out_shape is [N_batch, C_out, H_out, W_out] for Conv2d, or
            # [N_batch, out_features] for Linear.
            #
            # Done columnwise on the flattened child array: the per-row Python
            # loop this replaces was O(total coordinates) in boxed objects,
            # which the held-class blow-up makes unaffordable. `bad_bounds`
            # now counts offending COORDINATES rather than rows; the message
            # says so, and the first offender is still reported exactly.
            bad_bounds: list[int] = []
            first_bad = None
            flat = mask_col.combine_chunks().flatten()
            c_arr = flat.field("c")
            h_arr = flat.field("h")
            w_arr = flat.field("w")

            def _out_of_range(arr, lo, hi):
                return pc.or_(pc.less(arr, lo), pc.greater_equal(arr, hi))

            if layer_type == "Conv2d":
                _, C_out, H_out, W_out = out_shape
                bad = pc.or_(
                    _out_of_range(c_arr, 0, C_out),
                    pc.or_(_out_of_range(h_arr, 0, H_out),
                           _out_of_range(w_arr, 0, W_out)),
                )
                bounds_desc = (C_out, H_out, W_out)
            elif layer_type == "Linear":
                _, out_features = out_shape
                bad = pc.or_(
                    pc.or_(pc.not_equal(c_arr, 0), pc.not_equal(h_arr, 0)),
                    _out_of_range(w_arr, 0, out_features),
                )
                bounds_desc = out_features
            else:
                bad = None

            if bad is not None:
                n_bad = pc.sum(bad).as_py() or 0
                if n_bad:
                    k = pc.index(bad, True).as_py()
                    # Which row owns coordinate k: the list offsets are
                    # exactly the cumulative mask lengths.
                    row = int(np.searchsorted(np.cumsum(mask_len), k,
                                              side="right"))
                    first_bad = (row, c_arr[k].as_py(), h_arr[k].as_py(),
                                 w_arr[k].as_py(), bounds_desc)
                    bad_bounds = [row] * int(n_bad)
            if bad is None:
                _log(f"FM bounds check skipped (unknown layer_type "
                     f"{layer_type!r})", args.quiet)
                bad_bounds = []
                first_bad = None

            if bad_bounds:
                failures.append(
                    f"{len(bad_bounds)} coordinates lie outside the "
                    f"feature-map bounds; first: row {first_bad[0]} "
                    f"(c,h,w)=({first_bad[1]},{first_bad[2]},{first_bad[3]}) "
                    f"vs bounds {first_bad[4]}"
                )
            elif first_bad is None and (layer_type in ("Conv2d", "Linear")):
                shape_str = (f"(C_out={out_shape[1]}, H_out={out_shape[2]}, "
                             f"W_out={out_shape[3]})"
                             if layer_type == "Conv2d"
                             else f"out_features={out_shape[1]}")
                _log(f"all mask_coords within feature-map bounds {shape_str}",
                     args.quiet)

    # ---- 9. residency_cycles well-formed (R30) ------------------------------
    # A wrong weight does not crash anything downstream; it silently biases
    # every FIT number toward the streaming registers. So it is checked here,
    # per file, rather than trusted.
    if "residency_cycles" not in cols:
        failures.append(
            "column residency_cycles missing — this file is schema v1, "
            "produced by the pre-fix injector (R30: no compatibility shim)"
        )
    else:
        resid = cols["residency_cycles"]
        bad_low = [i for i in range(n_rows) if resid[i] < 1]
        if bad_low:
            failures.append(
                f"{len(bad_low)} rows have residency_cycles < 1; first row "
                f"{bad_low[0]} (value {resid[bad_low[0]]})"
            )
        else:
            _log("residency_cycles >= 1 on every row", args.quiet)

        dataflow = cols["dataflow"][0]
        held_name = REGISTER_NAMES.get(HELD_REGISTER.get(dataflow))
        streaming_bad = [
            i for i in range(n_rows)
            if cols["register"][i] != held_name and resid[i] != 1
        ]
        if streaming_bad:
            i = streaming_bad[0]
            failures.append(
                f"{len(streaming_bad)} STREAMING rows carry a weight != 1; "
                f"first: row {i} register={cols['register'][i]} "
                f"weight={resid[i]}. A streaming register is rewritten from an "
                f"independent source every posedge, so its exposure is one "
                f"cycle (R29)."
            )
        else:
            _log(f"streaming-class rows all weigh 1 ({dataflow}: held class is "
                 f"{held_name})", args.quiet)

        # Closure invariant (R29.1): recompute the weights from the T_map + pass
        # schedule and require an exact match, not merely a plausible shape.
        if args.tmap is not None and args.tmap.exists():
            tmap = TMap.from_json(args.tmap)
            try:
                pass_map = PassMap.from_tmap_meta(
                    tmap.meta, dataflow=dataflow,
                    pe_rows=args.pe_rows, pe_cols=args.pe_cols,
                )
            except Exception as exc:                          # noqa: BLE001
                _log(f"closure check skipped (no pass schedule: {exc})",
                     args.quiet)
            else:
                expected: dict[tuple, int] = {}
                for pe, cycles in tmap.active.items():
                    for reg, name in REGISTER_NAMES.items():
                        for cyc, w in residency_cycles_for_pe(
                                cycles, reg, dataflow, pass_map).items():
                            expected[(pe[0], pe[1], name, cyc)] = w
                mismatches = 0
                first_bad_w = None
                for i in range(n_rows):
                    key = (cols["PE_r"][i], cols["PE_c"][i],
                           cols["register"][i], cols["cycle"][i])
                    want = expected.get(key)
                    if want is None or want != resid[i]:
                        mismatches += 1
                        if first_bad_w is None:
                            first_bad_w = (key, resid[i], want)
                if mismatches:
                    failures.append(
                        f"{mismatches} rows have a residency_cycles value that "
                        f"disagrees with the T_map + pass schedule; first: "
                        f"{first_bad_w[0]} stored={first_bad_w[1]} "
                        f"expected={first_bad_w[2]}"
                    )
                else:
                    _log("residency_cycles reproduces the T_map + pass "
                         "schedule exactly (R29.1 closure)", args.quiet)

    # ---- 10. R31 bit-independence proof obligation --------------------------
    # An analytically generated file was BUILT as `predicted ∩ {co != 0}`, so
    # re-deriving the co-operand here would re-run the producer's own arithmetic
    # and always agree. That is not evidence, it is an echo. The discharge for
    # such a file has to come from outside: a passing compare_libraries diff
    # against a simulated library. Absence of that report is a failure, not a
    # skip — same stance as an unrunnable proof obligation below.
    generator = (md.get(b"phase1_library_generator") or b"rtl").decode()
    if generator == "analytical":
        if args.r31_report is None or not args.r31_report.exists():
            failures.append(
                "check #10 is circular for an analytically generated file, and "
                "no --r31-report was supplied. R31 must be discharged by a "
                "compare_libraries diff against a simulated library."
            )
        else:
            text = args.r31_report.read_text(errors="replace")
            if "row-identical" not in text:
                failures.append(
                    f"--r31-report {args.r31_report} does not record a passing "
                    f"comparison (no 'row-identical' line)."
                )
            elif args.parquet.name not in text:
                # Any passing report would otherwise satisfy any file. The first
                # time this guard ran it was handed TrafficSignNet L02's report
                # for a LeNet-5 L00 parquet and said [OK] — a report has to be
                # about the file it vouches for.
                failures.append(
                    f"--r31-report {args.r31_report} never mentions "
                    f"{args.parquet.name}: it vouches for a different library. "
                    f"Run compare_libraries on THIS file."
                )
            else:
                _log(f"R31 discharged externally by {args.r31_report} "
                     f"(check #10 skipped: circular for generator=analytical)",
                     args.quiet)
    elif args.r31_samples <= 0:
        _log("R31 check #10 disabled (--r31-samples 0)", args.quiet)
    elif args.tmap is None or not args.tmap.exists():
        _log("R31 check #10 skipped (needs --tmap for the pass schedule)",
             args.quiet)
    elif "residency_cycles" not in cols:
        _log("R31 check #10 skipped (schema v1 file already failed check #9)",
             args.quiet)
    else:
        try:
            r31_failures, r31_notes = _check_r31(cols, mask_col, n_rows, args)
        except Exception as exc:                              # noqa: BLE001
            failures.append(
                f"R31 check #10 could not run ({type(exc).__name__}: {exc}). "
                f"It is a proof obligation — an unrunnable check is a failure, "
                f"not a skip."
            )
        else:
            failures.extend(r31_failures)
            for note in r31_notes:
                _log(note, args.quiet, ok=not r31_failures)

    # ---- summary ----------------------------------------------------------
    print()
    if failures:
        print(f"[FAIL] {len(failures)} check(s) failed:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("[OK] Gate 12 verification — all checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
