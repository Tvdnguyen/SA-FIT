"""CLI driver — merge per-shard Parquet files into one per-layer Parquet.

Usage:

    python -m phase1.algorithm2.merge \
        --shard-dir runs/library/lenet5_WS_PE8x8/L04_Linear_15/ \
        --out       runs/library/lenet5_WS_PE8x8/L04_Linear_15.parquet \
        [--remove-shards]

Behavior:
  - Globs `<shard-dir>/*__shard*.parquet`, validates schema, concatenates
    in sorted order (so the final Parquet is byte-deterministic).
  - Verifies every (PE, register, cycle) combination appears at most once
    (i.e. no two shards processed the same task — a SLURM array bug
    canary).
  - Writes the merged file with the same compression as the shards.
  - Optionally removes the per-shard files after a successful merge.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .parquet_schema import LIBRARY_SCHEMA, LIBRARY_SCHEMA_VERSION


def _build_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--remove-shards", action="store_true",
                    help="delete the per-shard Parquet files after merge")
    ap.add_argument("--skip-dup-check", action="store_true",
                    help="skip the (PE, register, cycle) uniqueness check "
                         "(saves memory on very large layers)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_args().parse_args(argv)

    shards = sorted(args.shard_dir.glob("*__shard*.parquet"))
    if not shards:
        print(f"ERROR: no shard files found under {args.shard_dir}",
              file=sys.stderr)
        return 2

    tables: list[pa.Table] = []
    generators: set[str] = set()
    for s in shards:
        t = pq.read_table(s)
        if t.schema.remove_metadata() != LIBRARY_SCHEMA.remove_metadata():
            print(f"ERROR: shard {s.name} schema mismatch:\n"
                  f"  shard:  {t.schema}\n"
                  f"  golden: {LIBRARY_SCHEMA}",
                  file=sys.stderr)
            return 3
        md = t.schema.metadata or {}
        generators.add(
            (md.get(b"phase1_library_generator") or b"rtl").decode())
        tables.append(t)

    # A merged library is only as trustworthy as its weakest shard, and the two
    # engines carry different evidence (simulated vs computed). Silently mixing
    # them would produce a file no provenance tag could describe honestly.
    if len(generators) > 1:
        print(f"ERROR: shards disagree on generator: {sorted(generators)}. "
              f"Re-run the whole layer with one engine.", file=sys.stderr)
        return 5
    generator = generators.pop() if generators else "rtl"

    merged = pa.concat_tables(tables, promote_options="none")
    n_rows = merged.num_rows

    if not args.skip_dup_check and n_rows > 0:
        # (PE_r, PE_c, register, cycle) must be unique within a layer.
        pe_r = merged.column("PE_r").to_pylist()
        pe_c = merged.column("PE_c").to_pylist()
        reg  = merged.column("register").to_pylist()
        cyc  = merged.column("cycle").to_pylist()
        seen: set[tuple[int, int, str, int]] = set()
        dups: list[tuple[int, int, str, int]] = []
        for k in zip(pe_r, pe_c, reg, cyc):
            if k in seen:
                dups.append(k)
            seen.add(k)
        if dups:
            print(f"ERROR: {len(dups)} duplicate task rows across shards. "
                  f"First: {dups[0]}", file=sys.stderr)
            return 4

    merged = merged.replace_schema_metadata({
        "phase1_library_schema_version": LIBRARY_SCHEMA_VERSION,
        "phase1_library_generator": generator,
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(merged, args.out, compression="zstd")
    print(f"merged {len(shards)} shards → {args.out} "
          f"(rows={n_rows}, generator={generator})")

    if args.remove_shards:
        for s in shards:
            s.unlink()
        print(f"removed {len(shards)} shard files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
