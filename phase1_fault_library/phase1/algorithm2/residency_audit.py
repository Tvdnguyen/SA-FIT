"""CLI — residency amplification table across every layer of the library.

`verify.py` check #9 already proves the residency column is well formed: every
value >= 1, exactly 1 on each streaming-class row, and equal to the weight
recomputed from the T_map and the pass schedule. That is a per-file pass/fail.

What it does not produce is the quantity a consumer needs before it trusts a
recomputed FIT number: how far the corrected weighting moves the answer. That
is the ratio

    A = sum(residency_cycles) / n_rows          per (dataflow, register)

which is the mean exposure a single library row stands for. Because
`(PE_r, PE_c, register, cycle)` is unique (check #5), `n_rows` within a
(PE, register) group is exactly that group's distinct-cycle count, so A is the
factor between summing the column and counting rows. A stays at 1.0 for the six
streaming classes and rises above it for the three held ones, and a FIT number
that shifts by an amount unrelated to A on its layer is a signal to stop rather
than publish.

The audit also re-checks the one invariant a per-file verifier cannot see from
inside a single register: per (PE, register), `sum(residency_cycles)` must not
exceed the layer's execution length. Exceeding it means two hold intervals were
credited the same cycle twice.

That check needs the right execution length, and the library alone cannot give
it. `max(cycle) + 1` is the last cycle on which some PE was *active*, which
under OS falls short of the end of the run: the accumulator is still held
through the drain, after the last MAC. The T_map records the real figure in
`meta.total_cycles`, so the audit reads it from there and reports the gap
between the two. That gap is not a bookkeeping detail — `phase2/fit_pe.py`
normalises residency by `max(cycle)+1`, so every layer whose drain tail is long
carries a residency inflated by exactly this ratio, and layers are inflated by
different amounts, which is what breaks a cross-layer composition.

Usage:
  python -m phase1.algorithm2.residency_audit \
      --library runs/library \
      --tmaps   runs/tmaps \
      --output  runs/<date>/residency_audit/residency_audit.csv
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import pandas as pd

# The register that is held (not rewritten every posedge) under each dataflow.
# Held classes carry residency > 1; the other two registers stream and carry
# exactly 1. Mirrors phase1.algorithm2.tasks.HELD_REGISTER.
HELD_REGISTER = {"WS": "weight", "IS": "input", "OS": "partial_sum"}

_DIR_RE = re.compile(r"^(?P<model>.+)_(?P<dataflow>WS|IS|OS)_PE(?P<rows>\d+)x(?P<cols>\d+)$")

_COLUMNS = ["PE_r", "PE_c", "register", "cycle", "residency_cycles"]


def tmap_total_cycles(tmap: Path) -> int:
    """The layer's true execution length, from the T_map the campaign profiled."""
    with gzip.open(tmap, "rt") as fh:
        meta = json.load(fh).get("meta", {})
    n = meta.get("total_cycles")
    if not isinstance(n, int) or n < 1:
        raise SystemExit(
            f"{tmap}: meta.total_cycles missing or not a positive int ({n!r}). "
            "Without it the residency bound has no denominator to be checked "
            "against, and the library's max(cycle)+1 is known to understate it."
        )
    return n


def audit_layer(parquet: Path, model: str, dataflow: str,
                tmap: Path | None) -> list[dict]:
    """One row per (register) for a single layer file."""
    df = pd.read_parquet(parquet, columns=_COLUMNS)
    if df.empty:
        raise SystemExit(f"{parquet}: no rows — an empty layer file is not a valid library entry")

    n_lib = int(df["cycle"].max()) + 1          # what fit_pe.py currently uses
    n_tmap = tmap_total_cycles(tmap) if tmap is not None else None
    n_total = n_tmap if n_tmap is not None else n_lib
    held = HELD_REGISTER[dataflow]

    per_pe = (
        df.groupby(["PE_r", "PE_c", "register"])["residency_cycles"]
        .sum()
        .reset_index(name="pe_sum")
    )

    out = []
    for reg, grp in df.groupby("register"):
        pe_sums = per_pe.loc[per_pe["register"] == reg, "pe_sum"]
        n_rows = int(len(grp))
        sum_resid = int(grp["residency_cycles"].sum())
        streaming = reg != held
        out.append({
            "model": model,
            "dataflow": dataflow,
            "layer": parquet.stem,
            "register": reg,
            "class": "streaming" if streaming else "held",
            "n_rows": n_rows,
            "sum_residency": sum_resid,
            "amplification": round(sum_resid / n_rows, 4),
            "resid_min": int(grp["residency_cycles"].min()),
            "resid_max": int(grp["residency_cycles"].max()),
            "n_total_cycles": n_total,
            "n_total_library": n_lib,
            "n_total_tmap": n_tmap if n_tmap is not None else "",
            # The factor fit_pe.py inflates this layer's residency by, because
            # it normalises with the library figure instead of the real one.
            "n_total_inflation": (round(n_tmap / n_lib, 4)
                                  if n_tmap is not None else ""),
            "max_pe_sum": int(pe_sums.max()),
            "pe_sum_over_n_total": int((pe_sums > n_total).sum()),
            "streaming_not_one": int((grp["residency_cycles"] != 1).sum()) if streaming else 0,
        })
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", type=Path, required=True,
                    help="library root holding <model>_<dataflow>_PE<R>x<C>/ dirs")
    ap.add_argument("--tmaps", type=Path, default=None,
                    help="T_map root, same context dir names. Supplies the real "
                         "execution length; without it the bound is checked "
                         "against max(cycle)+1, which understates it under OS")
    ap.add_argument("--output", type=Path, required=True,
                    help="destination CSV")
    args = ap.parse_args(argv)

    if not args.library.is_dir():
        raise SystemExit(f"--library {args.library} is not a directory")
    if args.tmaps is not None and not args.tmaps.is_dir():
        raise SystemExit(f"--tmaps {args.tmaps} is not a directory")

    rows: list[dict] = []
    n_files = 0
    for d in sorted(p for p in args.library.iterdir() if p.is_dir()):
        m = _DIR_RE.match(d.name)
        if m is None:
            print(f"skip {d.name}: not a <model>_<dataflow>_PE<R>x<C> directory")
            continue
        parquets = sorted(d.glob("*.parquet"))
        if not parquets:
            print(f"skip {d.name}: no parquet")
            continue
        for pq in parquets:
            tmap = None
            if args.tmaps is not None:
                tmap = args.tmaps / d.name / f"{pq.stem}.json.gz"
                if not tmap.is_file():
                    raise SystemExit(
                        f"T_map missing for {d.name}/{pq.stem} at {tmap}. "
                        "Refusing to fall back to max(cycle)+1 silently: that "
                        "is the denominator this audit exists to question."
                    )
            rows.extend(audit_layer(pq, m["model"], m["dataflow"], tmap))
            n_files += 1
            print(f"  audited {d.name}/{pq.stem}")

    if not rows:
        raise SystemExit(f"no layers audited under {args.library}")

    df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nwrote {args.output}  layers={n_files}  rows={len(df)}")

    # ---- invariants -------------------------------------------------------
    failures = []
    bad_stream = df[df["streaming_not_one"] > 0]
    if not bad_stream.empty:
        failures.append(
            f"{len(bad_stream)} streaming (dataflow, register) classes carry a "
            f"residency != 1; first: {bad_stream.iloc[0].to_dict()}"
        )
    bad_bound = df[df["pe_sum_over_n_total"] > 0]
    if not bad_bound.empty:
        failures.append(
            f"{len(bad_bound)} classes have a PE whose summed residency exceeds "
            f"the layer's execution length (overlapping hold intervals); first: "
            f"{bad_bound.iloc[0].to_dict()}"
        )
    if (df["resid_min"] < 1).any():
        failures.append("residency_cycles < 1 present")

    # ---- the denominator fit_pe.py actually uses --------------------------
    if "n_total_inflation" in df and (df["n_total_inflation"] != "").any():
        inf = df[df["n_total_inflation"] != ""].copy()
        inf["n_total_inflation"] = inf["n_total_inflation"].astype(float)
        layers = inf.drop_duplicates(subset=["model", "dataflow", "layer"])
        off = layers[layers["n_total_inflation"] > 1.0].sort_values(
            "n_total_inflation", ascending=False)
        print(f"\nExecution length: the library's max(cycle)+1 understates the "
              f"T_map's total_cycles on {len(off)} of {len(layers)} layers.")
        print("fit_pe.py divides by the library figure, so each of these layers "
              "carries a residency inflated by the factor shown, and layers are "
              "inflated by different amounts.\n")
        for _, r in off.head(12).iterrows():
            print(f"  {r['model']:<16} {r['dataflow']:<3} {r['layer']:<28} "
                  f"lib={int(r['n_total_library']):<7} tmap={int(r['n_total_tmap']):<7} "
                  f"x{r['n_total_inflation']:.3f}")
        if len(off) > 12:
            print(f"  ... {len(off) - 12} more layers, all in the CSV")

    # ---- the amplification table -----------------------------------------
    print("\nAmplification A = sum(residency_cycles) / n_rows, by (dataflow, register).")
    print("A FIT number must move with the A of its own layer, or the move is not "
          "the weighting fix.\n")
    # Plain named aggregation, not groupby.apply: the local and cluster pandas
    # differ by a major version and apply's group-column handling changed
    # between them.
    agg = (
        df.groupby(["dataflow", "register", "class"], as_index=False)
        .agg(n_layers=("n_rows", "size"),
             tot_resid=("sum_residency", "sum"),
             tot_rows=("n_rows", "sum"),
             A_min=("amplification", "min"),
             A_max=("amplification", "max"))
    )
    agg["A_mean"] = agg["tot_resid"] / agg["tot_rows"]
    for _, r in agg.iterrows():
        print(f"  {r['dataflow']:<3} {r['register']:<13} {r['class']:<9} "
              f"layers={int(r['n_layers']):<3} A={r['A_mean']:.4f} "
              f"[{r['A_min']:.4f}, {r['A_max']:.4f}]")

    if failures:
        print("\nFAIL")
        for f in failures:
            print(f"  {f}")
        sys.exit(1)
    print("\nOK — every invariant holds")


if __name__ == "__main__":
    main()
