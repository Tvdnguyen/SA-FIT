"""Fault-pattern distribution across the whole library.

Answers two questions the campaign is actually for:

  1. What fraction of injections produce each pattern shape?
  2. Where does an SEU land, per (dataflow, register)? That is the 3x3 table the
     taxonomy claim of R32 stands or falls on — after the persistence fix the
     shape is set by the operand's IDENTITY (weight -> one channel over many
     spatial positions; input -> one spatial position over many channels;
     partial_sum -> single), while stationarity only sets the group LENGTH.

Shapes are reported in GEMM terms, which is how they are stored:
`column_group` = fixed output column, many rows; `row_group` = fixed row, many
columns. `analyze_topology.py --domain fm` is what maps those to the
feature-map names used in the manuscript (GEMM row_group -> FM multi_channel,
GEMM column_group -> FM Row-Group).

    python -m speed.pattern_stats [--root runs/library_analytical] [--per-model]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

_SHAPES = ("single", "row_group", "column_group", "diagonal", "empty")
_COLS = ["dataflow", "model", "register", "pattern_shape",
         "n_corrupted", "residency_cycles"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path,
                    default=Path("runs/library_analytical"))
    ap.add_argument("--per-model", action="store_true")
    ap.add_argument("--model", default=None,
                    help="restrict every table to one model "
                         "(traffic_sign_net / lenet5 / small_resnet)")
    args = ap.parse_args(argv)

    files = sorted(args.root.glob("*/L*.parquet"))
    if args.model:
        # Directory name is "<model>_<DF>_PE<r>x<c>"; anchor on the trailing
        # "_PE" so "lenet5" cannot also match a hypothetical "lenet5_wide".
        files = [f for f in files
                 if f.parent.name.split("_PE")[0].rsplit("_", 1)[0] == args.model]
    if not files:
        print(f"no parquet under {args.root}", file=sys.stderr)
        return 2

    # key -> [rows, coords, residency-weighted rows]
    by_dfreg: dict[tuple, dict] = defaultdict(
        lambda: {"rows": 0, "coords": 0, "resid": 0,
                 "shapes": defaultdict(int), "max": 0})
    by_model: dict[tuple, dict] = defaultdict(
        lambda: {"rows": 0, "coords": 0, "shapes": defaultdict(int)})
    total = {"rows": 0, "coords": 0, "shapes": defaultdict(int)}

    for f in files:
        t = pq.read_table(f, columns=_COLS)
        df = t.column("dataflow")[0].as_py()
        model = t.column("model")[0].as_py()
        g = (t.group_by(["register", "pattern_shape"])
              .aggregate([("n_corrupted", "sum"), ("n_corrupted", "count"),
                          ("n_corrupted", "max"), ("residency_cycles", "sum")]))
        for i in range(g.num_rows):
            reg = g.column("register")[i].as_py()
            shape = g.column("pattern_shape")[i].as_py()
            n = g.column("n_corrupted_count")[i].as_py()
            c = g.column("n_corrupted_sum")[i].as_py() or 0
            mx = g.column("n_corrupted_max")[i].as_py() or 0
            r = g.column("residency_cycles_sum")[i].as_py() or 0
            d = by_dfreg[(df, reg)]
            d["rows"] += n; d["coords"] += c; d["resid"] += r
            d["shapes"][shape] += n
            d["max"] = max(d["max"], mx)
            m = by_model[(model, df, reg)]
            m["rows"] += n; m["coords"] += c; m["shapes"][shape] += n
            total["rows"] += n; total["coords"] += c
            total["shapes"][shape] += n

    scope = args.model or "all models"
    print(f"# Fault-pattern distribution — {scope} — {args.root}")
    print(f"\n{len(files)} layer files, {total['rows']:,} injections, "
          f"{total['coords']:,} corrupted coordinates.\n")

    print("## Overall shape mix\n")
    print("| pattern_shape | injections | share |")
    print("|---|---|---|")
    for s in _SHAPES:
        n = total["shapes"].get(s, 0)
        if n:
            print(f"| {s} | {n:,} | {100 * n / total['rows']:.2f}% |")

    print("\n## Where an SEU lands: dataflow x register\n")
    print("| dataflow | register | class | injections | mean cells | max cells "
          "| dominant shape (share) | mean residency |")
    print("|---|---|---|---|---|---|---|---|")
    held = {"WS": "weight", "IS": "input", "OS": "partial_sum"}
    for df in ("WS", "IS", "OS"):
        for reg in ("input", "weight", "partial_sum"):
            d = by_dfreg.get((df, reg))
            if not d:
                continue
            klass = "HELD" if held[df] == reg else "streaming"
            top = max(d["shapes"].items(), key=lambda kv: kv[1])
            print(f"| {df} | {reg} | {klass} | {d['rows']:,} | "
                  f"{d['coords'] / d['rows']:.2f} | {d['max']} | "
                  f"{top[0]} ({100 * top[1] / d['rows']:.1f}%) | "
                  f"{d['resid'] / d['rows']:.2f} |")

    print("\n## Shape breakdown per dataflow x register\n")
    print("| dataflow | register | " + " | ".join(_SHAPES) + " |")
    print("|---|---|" + "---|" * len(_SHAPES))
    for df in ("WS", "IS", "OS"):
        for reg in ("input", "weight", "partial_sum"):
            d = by_dfreg.get((df, reg))
            if not d:
                continue
            cells = []
            for s in _SHAPES:
                n = d["shapes"].get(s, 0)
                cells.append(f"{100 * n / d['rows']:.1f}%" if n else "—")
            print(f"| {df} | {reg} | " + " | ".join(cells) + " |")

    if args.per_model:
        print("\n## Per model\n")
        print("| model | dataflow | register | injections | mean cells |")
        print("|---|---|---|---|---|")
        for (model, df, reg), m in sorted(by_model.items()):
            print(f"| {model} | {df} | {reg} | {m['rows']:,} | "
                  f"{m['coords'] / m['rows']:.2f} |")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.exit(main())
