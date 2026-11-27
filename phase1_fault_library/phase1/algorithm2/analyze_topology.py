#!/usr/bin/env python3
"""Empirical topology distribution dump for the Phase 1 fault library.

Reads one or more per-layer Parquet files produced by Algorithm 2 and
prints the observed distribution of `pattern_shape` sliced by
`(dataflow, layer_type, register)`. This is a DESCRIPTIVE tool — it
does not compute a verdict against the proposal, because the proposal
§4.2 figure shows topology categories qualitatively (Fig. 5/6 in the
proposal are schematic diagrams, not quantitative bars). The user is
expected to read the empirical tables and judge whether the
distribution looks reasonable given the dataflow physics.

Pattern-shape vocabulary (from `phase1/algorithm2/worker.py`):

    single        — 1 corrupted cell (typically stationary register)
    row_group     — multiple cells in same GEMM row (streaming operand)
    column_group  — multiple cells in same GEMM column (streaming operand)
    diagonal      — diagonal pattern (rare; some OS configurations)
    empty         — no fault observable (zero-masking on A/B operand)

**Important caveat (read before interpreting output):** the mapping
from `pattern_shape` (defined on the 2D GEMM tile) to the proposal's
fault-topology categories (Single / Row-Group / Multi-Channel, defined
on the post-im2col 3D feature map) is dataflow-dependent. Given the
GEMM convention used here (A shape (N·H_out·W_out, K), B shape (K,
C_out), so M-axis indexes spatial (b, h_out, w_out) and N-axis indexes
output channel c_out — see `golden_cache.py:219-222`):

  - GEMM `row_group` (fixed m, varying n) ↔ fixed spatial position,
    multiple output channels ↔ **Multi-Channel fault** (proposal §4.2 #3)
  - GEMM `column_group` (fixed n, varying m) ↔ fixed channel, multiple
    spatial cells ↔ **Row-Group / spatial cluster** (proposal §4.2 #2)
  - GEMM `single` ↔ exactly 1 (c, h, w) cell ↔ Single fault (#1)

This script does NOT attempt that projection — it reports raw
`pattern_shape` counts on the GEMM tile only. If the user needs
feature-map topology stats (e.g. "how many channels are touched per
fault"), that should be a separate tool that consumes `mask_coords`
directly (which IS stored in 3D feature-map (c, h, w) domain).

Pipeline:
  1. Resolve --paths (files + directories). Skip `*__shard*.parquet`
     by default (those are intermediate partials — would double-count
     when the merged file is also present).
  2. Load 5 cheap string columns per file (skip heavy `mask_coords`).
  3. Aggregate by (model, dataflow, layer_type, register, layer_name).
  4. Print per-layer summary, per-register breakdown, per-(model,DF)
     totals — three levels of aggregation, coarsest first to spot
     anomalies at a glance.
  5. Optionally write a long-form CSV (--csv-out).

Exit codes:
  0  ran cleanly (with output)
  2  no Parquet files resolved
  3  all resolved Parquets were empty

Example:

    python -m phase1.algorithm2.analyze_topology \\
        --paths runs/library/traffic_sign_net_WS_PE8x8 \\
                runs/library/traffic_sign_net_IS_PE8x8 \\
        --csv-out runs/analysis/topo_traffic_sign_net.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pyarrow.parquet as pq


PATTERN_SHAPES = ("single", "row_group", "column_group", "diagonal", "empty")
PROJECT_COLUMNS = ["model", "dataflow", "register", "layer_name",
                   "layer_type", "pattern_shape"]

# GEMM-tile label  →  Output feature-map label (proposal §4.2 naming).
# Derivation: inverse col2im is bijective, A shape (N·H_out·W_out, K) and
# B shape (K, C_out) put spatial on the GEMM M-axis and channels on the
# GEMM N-axis. Therefore:
#   - GEMM row_group    (fixed m, varying n) ↔ FM Multi-Channel  (1 spatial, many c)
#   - GEMM column_group (fixed n, varying m) ↔ FM Row-Group      (1 c, many spatial)
#   - single / diagonal / empty stay the same in name
# This is the user-facing translation. It does NOT touch the on-disk
# `pattern_shape` column — it is applied at aggregation / print time only.
GEMM_TO_FM_LABEL = {
    "single":       "single",
    "row_group":    "multi_channel",   # was GEMM row → FM Multi-Channel
    "column_group": "row_group",       # was GEMM col → FM Row-Group (spatial cluster)
    "diagonal":     "diagonal",
    "empty":        "empty",
}

FM_PATTERN_SHAPES = ("single", "row_group", "multi_channel", "diagonal", "empty")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def _discover(paths: Iterable[Path], include_shards: bool,
              recursive: bool) -> List[Path]:
    found: List[Path] = []
    seen = set()
    for p in paths:
        if not p.exists():
            print(f"warning: path does not exist: {p}", file=sys.stderr)
            continue
        if p.is_file():
            files: List[Path] = [p]
        else:
            pattern = "**/*.parquet" if recursive else "*.parquet"
            files = sorted(p.glob(pattern))
        for f in files:
            if not include_shards and "__shard" in f.name:
                continue
            r = f.resolve()
            if r in seen:
                continue
            seen.add(r)
            found.append(f)
    return found


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

AggKey = Tuple[str, str, str, str, str]  # model, dataflow, layer_type, register, layer_name


def _aggregate(files: Iterable[Path]) -> Tuple[Dict[AggKey, Dict[str, int]], int]:
    acc: Dict[AggKey, Dict[str, int]] = defaultdict(
        lambda: {s: 0 for s in PATTERN_SHAPES}
    )
    total = 0
    for f in files:
        try:
            tbl = pq.read_table(f, columns=PROJECT_COLUMNS)
        except Exception as exc:                            # noqa: BLE001
            print(f"warning: failed to read {f}: {exc}", file=sys.stderr)
            continue
        if tbl.num_rows == 0:
            continue
        total += tbl.num_rows
        d = tbl.to_pydict()
        for i in range(tbl.num_rows):
            key: AggKey = (
                d["model"][i], d["dataflow"][i], d["layer_type"][i],
                d["register"][i], d["layer_name"][i],
            )
            ps = d["pattern_shape"][i]
            if ps not in acc[key]:
                acc[key][ps] = 0
            acc[key][ps] += 1
    return acc, total


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def _fmt_pct(n: int, total: int) -> str:
    if total == 0:
        return "    -"
    return f"{100.0 * n / total:5.1f}"


def _rollup(agg: Dict[AggKey, Dict[str, int]],
            key_fn) -> Dict[tuple, Dict[str, int]]:
    out: Dict[tuple, Dict[str, int]] = defaultdict(
        lambda: {s: 0 for s in PATTERN_SHAPES}
    )
    for k, counts in agg.items():
        nk = key_fn(k)
        for s, c in counts.items():
            out[nk][s] = out[nk].get(s, 0) + c
    return out


def _print_table(title: str, header: str, rows: List[str]) -> None:
    print()
    print(f"=== {title} ===")
    print(header)
    for r in rows:
        print(r)


def _translate_to_fm(counts: Dict[str, int]) -> Dict[str, int]:
    """Apply the GEMM→FM label translation. Pure post-processing."""
    out = {s: 0 for s in FM_PATTERN_SHAPES}
    for gemm_label, c in counts.items():
        fm_label = GEMM_TO_FM_LABEL.get(gemm_label, gemm_label)
        out[fm_label] = out.get(fm_label, 0) + c
    return out


def _format_count_row(label_cells: str, counts: Dict[str, int],
                       use_fm: bool = True) -> str:
    counts = _translate_to_fm(counts) if use_fm else counts
    total = sum(counts.values())
    if use_fm:
        return (
            f"{label_cells} {total:>10d} "
            f"{_fmt_pct(counts['single'],        total):>8} "
            f"{_fmt_pct(counts['row_group'],     total):>8} "
            f"{_fmt_pct(counts['multi_channel'], total):>8} "
            f"{_fmt_pct(counts['diagonal'],      total):>6} "
            f"{_fmt_pct(counts['empty'],         total):>7}"
        )
    return (
        f"{label_cells} {total:>10d} "
        f"{_fmt_pct(counts['single'],       total):>8} "
        f"{_fmt_pct(counts['row_group'],    total):>8} "
        f"{_fmt_pct(counts['column_group'], total):>8} "
        f"{_fmt_pct(counts['diagonal'],     total):>6} "
        f"{_fmt_pct(counts['empty'],        total):>7}"
    )


PCT_HEADER_TAIL_FM = (
    f"{'n':>10} {'single%':>8} {'rowGrp%':>8} {'mChan%':>8} "
    f"{'diag%':>6} {'empty%':>7}"
)
PCT_HEADER_TAIL_GEMM = (
    f"{'n':>10} {'single%':>8} {'rowGrp%':>8} {'colGrp%':>8} "
    f"{'diag%':>6} {'empty%':>7}"
)
# Default header used by per-X printers when nothing overrides.
PCT_HEADER_TAIL = PCT_HEADER_TAIL_FM


def _print_per_layer(agg: Dict[AggKey, Dict[str, int]],
                      use_fm: bool = True) -> None:
    per_layer = _rollup(agg, lambda k: (k[0], k[1], k[2], k[4]))
    rows = []
    for k in sorted(per_layer.keys()):
        model, df, layer_type, name = k
        label = f"{model[:20]:<20} {df:<3} {name[:26]:<26}"
        rows.append(_format_count_row(label, per_layer[k], use_fm=use_fm))
    tail = PCT_HEADER_TAIL_FM if use_fm else PCT_HEADER_TAIL_GEMM
    header = (f"{'model':<20} {'DF':<3} {'layer':<26} " + tail)
    _print_table("Per-layer summary", header, rows)


def _print_per_register(agg: Dict[AggKey, Dict[str, int]],
                         use_fm: bool = True) -> None:
    per_reg = _rollup(agg, lambda k: (k[0], k[1], k[2], k[3]))
    rows = []
    for k in sorted(per_reg.keys()):
        model, df, layer_type, reg = k
        label = f"{model[:20]:<20} {df:<3} {layer_type:<8} {reg:<12}"
        rows.append(_format_count_row(label, per_reg[k], use_fm=use_fm))
    tail = PCT_HEADER_TAIL_FM if use_fm else PCT_HEADER_TAIL_GEMM
    header = (f"{'model':<20} {'DF':<3} {'type':<8} {'register':<12} " + tail)
    _print_table("Per-register breakdown (sums across layers of same model/DF/type)",
                 header, rows)


def _print_per_dataflow(agg: Dict[AggKey, Dict[str, int]],
                         use_fm: bool = True) -> None:
    per_df = _rollup(agg, lambda k: (k[0], k[1]))
    rows = []
    for k in sorted(per_df.keys()):
        model, df = k
        label = f"{model[:20]:<20} {df:<3}"
        rows.append(_format_count_row(label, per_df[k], use_fm=use_fm))
    tail = PCT_HEADER_TAIL_FM if use_fm else PCT_HEADER_TAIL_GEMM
    header = f"{'model':<20} {'DF':<3} " + tail
    _print_table("Per-(model, dataflow) totals", header, rows)


def _print_caveat(use_fm: bool) -> None:
    print()
    print("=== NOTE on interpretation ===")
    if use_fm:
        print(
            "  pattern_shape values shown above are translated from GEMM-tile\n"
            "  (the SA output domain, as written to Parquet) to OUTPUT FEATURE\n"
            "  MAP (proposal §4.2 naming) via the bijective inverse-col2im:\n"
            "    GEMM single       → FM single\n"
            "    GEMM row_group    → FM multi_channel  (1 spatial, many c)\n"
            "    GEMM column_group → FM row_group      (1 c, many spatial)\n"
            "    GEMM diagonal     → FM diagonal\n"
            "    GEMM empty        → FM empty\n"
            "  Phase 2 contract: mask_coords cells are ALREADY in feature-map\n"
            "  3D (c, h, w) space — no further col2im needed downstream. The\n"
            "  on-disk `pattern_shape` column remains in GEMM convention for\n"
            "  routing-debug fidelity; pass --domain gemm to see the raw\n"
            "  GEMM-domain labels.\n"
            "  'empty' is legitimate when im2col padding or Linear M=1\n"
            "  zero-row geometry multiplies the corruption by zero."
        )
    else:
        print(
            "  pattern_shape is the on-disk label classified in the 2D GEMM\n"
            "  tile domain — the SA output before inverse col2im. mask_coords\n"
            "  themselves live in the 3D output feature map (c, h, w). To see\n"
            "  the proposal §4.2 naming (Single / Row-Group / Multi-Channel),\n"
            "  omit --domain gemm (FM is the default)."
        )


def _write_csv(out: Path, agg: Dict[AggKey, Dict[str, int]],
                use_fm: bool = True) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "dataflow", "layer_type", "register",
                    "layer_name", "pattern_shape", "count", "domain"])
        if use_fm:
            for (model, df, lt, reg, ln), counts in sorted(agg.items()):
                fm_counts = _translate_to_fm(counts)
                for ps in FM_PATTERN_SHAPES:
                    w.writerow([model, df, lt, reg, ln, ps,
                                fm_counts.get(ps, 0), "feature_map"])
        else:
            for (model, df, lt, reg, ln), counts in sorted(agg.items()):
                for ps in PATTERN_SHAPES:
                    w.writerow([model, df, lt, reg, ln, ps,
                                counts.get(ps, 0), "gemm"])
    print(f"\nCSV written to {out} (domain={'fm' if use_fm else 'gemm'})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Dump empirical pattern_shape distribution for "
                    "Phase 1 fault library Parquets.",
    )
    ap.add_argument("--paths", type=Path, nargs="+", required=True,
                    help="one or more Parquet files OR directories")
    ap.add_argument("--recursive", action="store_true",
                    help="recurse into directories (default: only top level)")
    ap.add_argument("--include-shards", action="store_true",
                    help="include *__shard*.parquet partials "
                         "(default: skip to avoid double-counting)")
    ap.add_argument("--csv-out", type=Path, default=None,
                    help="optional: write long-form CSV here")
    ap.add_argument("--domain", choices=("fm", "gemm"), default="fm",
                    help="label domain to report. 'fm' (default) translates "
                         "GEMM-tile labels to feature-map labels (proposal "
                         "§4.2 naming). 'gemm' shows the raw on-disk labels.")
    return ap


def main(argv: List[str] | None = None) -> int:
    args = _build_args().parse_args(argv)
    files = _discover(args.paths, args.include_shards, args.recursive)
    if not files:
        print("no Parquet files resolved from --paths", file=sys.stderr)
        return 2

    print(f"loaded {len(files)} parquet file(s):", file=sys.stderr)
    for f in files:
        print(f"  {f}", file=sys.stderr)

    agg, total_rows = _aggregate(files)
    if total_rows == 0:
        print("all resolved Parquets were empty", file=sys.stderr)
        return 3

    use_fm = args.domain == "fm"
    domain_label = "feature-map (proposal §4.2 naming)" if use_fm else "GEMM-tile (on-disk)"
    print(f"\nTotal rows aggregated: {total_rows:,} | label domain: {domain_label}")
    _print_per_layer(agg, use_fm=use_fm)
    _print_per_register(agg, use_fm=use_fm)
    _print_per_dataflow(agg, use_fm=use_fm)
    _print_caveat(use_fm=use_fm)

    if args.csv_out is not None:
        _write_csv(args.csv_out, agg, use_fm=use_fm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
