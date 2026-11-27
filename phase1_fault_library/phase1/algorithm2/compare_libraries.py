"""CLI — diff two fault libraries for the same layer, row by row.

Built to compare an analytically generated library against a simulated one. The
comparison is worth doing, but only part of it carries information, and the
distinction matters enough to state up front:

**Guaranteed by construction, proves nothing.** Containment
(`RTL_mask ⊆ predict_tile_mask`) is already implied by any RTL campaign that
*completed*: `worker.py`'s cross-check raises on a violation and kills the job.
Likewise every quantity computed by shared code — pass resolution, tile offsets,
operand slicing, the extent clip, inverse col2im, `pattern_shape`,
`residency_cycles` — is identical in both engines by construction. A bug there
shifts both libraries the same way and is invisible here. Those pieces have
their own gates; this tool is not one of them.

**What agreement genuinely proves.** The campaign never enforced the other
direction — that every predicted cell with a non-zero co-operand *does* appear
in the simulator's diff. `verify.py` check #10 samples 1,000 strict-subset rows
per register. A full-library agreement extends that discharge from ~3,000 rows
to every task in the layer, at production geometry and production stimulus. That
is four orders of magnitude, and it is the half of Lemma `lem:bitindep` that
Phase 2 leans on when it reuses one MSB-derived mask across all eight bit tiers.

Exit codes: 0 = identical, 1 = mismatch, 2 = usage/IO error.

    python -m phase1.algorithm2.compare_libraries \
        --a runs/library/traffic_sign_net_WS_PE8x8/L02_Conv2d_8.parquet \
        --b runs/library_analytical/traffic_sign_net_WS_PE8x8/L02_Conv2d_8.parquet \
        [--max-report 20]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

_KEY = ("PE_r", "PE_c", "register", "cycle")
_DERIVED = ("n_corrupted", "pattern_shape", "residency_cycles")


def _build_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", type=Path, required=True,
                    help="first library (conventionally the RTL one)")
    ap.add_argument("--b", type=Path, required=True,
                    help="second library (conventionally the analytical one)")
    ap.add_argument("--max-report", type=int, default=10,
                    help="how many mismatching rows to print in full")
    ap.add_argument("--quiet", action="store_true")
    return ap


def _generator(table) -> str:
    md = table.schema.metadata or {}
    return (md.get(b"phase1_library_generator") or b"rtl").decode()


def _load(path: Path):
    """Key -> (mask set, derived tuple). Masks are materialized per row.

    Reads the scalar columns as Python lists and the mask column lazily, for the
    same reason verify.py does: a held-class layer carries two orders of
    magnitude more coordinates than it used to.
    """
    table = pq.read_table(path)
    cols = {n: table.column(n).to_pylist()
            for n in (*_KEY, *_DERIVED) if n in table.schema.names}
    mask_col = table.column("mask_coords")
    return table, cols, mask_col


def main(argv: list[str] | None = None) -> int:
    args = _build_args().parse_args(argv)
    for p in (args.a, args.b):
        if not p.exists():
            print(f"[FAIL] not found: {p}", file=sys.stderr)
            return 2

    ta, ca, ma = _load(args.a)
    tb, cb, mb = _load(args.b)
    gen_a, gen_b = _generator(ta), _generator(tb)
    print(f"A: {args.a}  rows={ta.num_rows}  generator={gen_a}")
    print(f"B: {args.b}  rows={tb.num_rows}  generator={gen_b}")
    if gen_a == gen_b:
        print(f"[note] both files were produced by the '{gen_a}' engine — this "
              f"compares two runs of the same method, not two methods.")

    index_b = {tuple(cb[k][i] for k in _KEY): i for i in range(tb.num_rows)}
    if len(index_b) != tb.num_rows:
        print("[FAIL] B has duplicate task keys; merge is broken",
              file=sys.stderr)
        return 1

    only_a: list[tuple] = []
    mismatched: list[tuple] = []
    derived_only: list[tuple] = []
    a_minus_b_cells: Counter[str] = Counter()
    b_minus_a_cells: Counter[str] = Counter()
    matched = 0
    reported = 0

    for i in range(ta.num_rows):
        key = tuple(ca[k][i] for k in _KEY)
        j = index_b.get(key)
        if j is None:
            only_a.append(key)
            continue
        set_a = {(c["c"], c["h"], c["w"]) for c in ma[i].as_py()}
        set_b = {(c["c"], c["h"], c["w"]) for c in mb[j].as_py()}
        reg = ca["register"][i]
        if set_a != set_b:
            mismatched.append(key)
            a_minus_b_cells[reg] += len(set_a - set_b)
            b_minus_a_cells[reg] += len(set_b - set_a)
            if reported < args.max_report:
                reported += 1
                print(f"\n  MISMATCH {key}")
                print(f"    in A not B ({len(set_a - set_b)}): "
                      f"{sorted(set_a - set_b)[:8]}")
                print(f"    in B not A ({len(set_b - set_a)}): "
                      f"{sorted(set_b - set_a)[:8]}")
            continue
        # Masks equal — the derived columns must then be equal too, or the
        # producer's own bookkeeping disagrees with its output.
        for col in _DERIVED:
            if col in ca and col in cb and ca[col][i] != cb[col][j]:
                derived_only.append((key, col, ca[col][i], cb[col][j]))
                break
        matched += 1

    only_b = tb.num_rows - (matched + len(mismatched))

    print(f"\nidentical rows      : {matched:,}")
    print(f"mask mismatches     : {len(mismatched):,}")
    print(f"rows only in A      : {len(only_a):,}")
    print(f"rows only in B      : {only_b:,}")
    print(f"derived-col only    : {len(derived_only):,}")

    if mismatched:
        print("\nper-register cell counts:")
        for reg in sorted(set(a_minus_b_cells) | set(b_minus_a_cells)):
            print(f"  {reg:<12} in A not B: {a_minus_b_cells[reg]:>10,}   "
                  f"in B not A: {b_minus_a_cells[reg]:>10,}")
        print(
            "\nA cell in the analytical library but not the simulated one means "
            "a non-zero co-operand failed to deposit an error: that falsifies "
            "Lemma lem:bitindep, or cooperand_at indexes the wrong operand. A "
            "cell in the simulated library but not the analytical one means the "
            "simulator deposited an error through a zero co-operand, which "
            "exact integer arithmetic forbids. Either way: STOP, do not "
            "generate analytically, and reproduce the single task on RTL."
        )
    for (key, col, va, vb) in derived_only[:args.max_report]:
        print(f"  DERIVED {key} {col}: A={va} B={vb}")

    print()
    if mismatched or only_a or only_b or derived_only:
        print("[FAIL] libraries differ.")
        return 1
    print(f"[OK] libraries are row-identical over {matched:,} tasks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
