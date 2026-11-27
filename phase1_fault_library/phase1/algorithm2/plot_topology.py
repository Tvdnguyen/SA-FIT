#!/usr/bin/env python3
"""Generate a stacked-bar plot of FM-domain fault topology per dataflow.

Reads `runs/analysis/topo_traffic_sign_net_FM_v3.csv` (or any CSV emitted by
`analyze_topology.py --domain fm`) and renders a per-dataflow stacked bar
chart matching the proposal §4.2 visual style (Single / Row-Group /
Multi-Channel, plus Empty as a tail bucket for honest zero-masking
disclosure).

Usage:
  python -m phase1.algorithm2.plot_topology \
      --csv runs/analysis/topo_traffic_sign_net_FM_v3.csv \
      --out runs/analysis/topo_traffic_sign_net_FM_v3.png \
      --title "Fault Pattern Topology — TrafficSignNet PE 8x8"
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Match the reference proposal §4.2 figure palette + hatch style.
SHAPE_COLORS = {
    "single":        "#a8d5b5",      # pale green
    "row_group":     "#e8d878",      # yellow
    "multi_channel": "#a89cc8",      # lavender
    "empty":         "#d0d0d0",      # neutral gray (honest disclosure)
}
SHAPE_HATCHES = {
    "single":        "",
    "row_group":     "//",
    "multi_channel": "xx",
    "empty":         "",
}
SHAPE_LABELS = {
    "single":        "Single Fault",
    "row_group":     "Row-Group Fault",
    "multi_channel": "Multi-Channel Fault\n(single spatial, many channels)",
    "empty":         "Empty (zero-masked)",
}
STACK_ORDER = ["single", "row_group", "multi_channel", "empty"]
DATAFLOW_ORDER = ["IS", "OS", "WS"]


def _build_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, required=True,
                    help="topology CSV from analyze_topology.py "
                         "(must be --domain fm)")
    ap.add_argument("--out", type=Path, required=True,
                    help="output image path (PNG/PDF/SVG by extension)")
    ap.add_argument("--title", type=str,
                    default="Fault Pattern Topology Classification",
                    help="figure title")
    ap.add_argument("--include-empty", action="store_true", default=True,
                    help="include 'empty' as a stack segment "
                         "(default: True for honest disclosure)")
    ap.add_argument("--normalize-no-empty", action="store_true",
                    help="re-normalize bars to exclude empty (matches the "
                         "proposal §4.2 figure which only shows 3 buckets); "
                         "annotates the dropped empty% on each bar")
    return ap


def _load_per_df(csv_path: Path) -> dict[str, dict[str, int]]:
    per_df: dict[str, dict[str, int]] = defaultdict(
        lambda: {s: 0 for s in STACK_ORDER}
    )
    with csv_path.open() as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            df = row["dataflow"]
            ps = row["pattern_shape"]
            count = int(row["count"])
            if ps in per_df[df]:
                per_df[df][ps] += count
    return per_df


def _to_percentages(counts: dict[str, int],
                     drop_empty: bool = False) -> tuple[dict[str, float], float]:
    total = sum(counts.values())
    if total == 0:
        return ({s: 0.0 for s in STACK_ORDER}, 0.0)
    empty_pct = 100.0 * counts.get("empty", 0) / total
    if drop_empty:
        non_empty_total = total - counts.get("empty", 0)
        if non_empty_total == 0:
            return ({s: 0.0 for s in STACK_ORDER}, empty_pct)
        return ({s: 100.0 * counts[s] / non_empty_total
                 for s in STACK_ORDER if s != "empty"} | {"empty": 0.0},
                empty_pct)
    return ({s: 100.0 * counts[s] / total for s in STACK_ORDER}, empty_pct)


def _render(per_df: dict[str, dict[str, int]],
             out_path: Path, title: str,
             drop_empty: bool) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(DATAFLOW_ORDER))
    bar_width = 0.45

    bottoms = np.zeros(len(DATAFLOW_ORDER))
    empty_pcts: list[float] = []

    for shape in STACK_ORDER:
        if drop_empty and shape == "empty":
            continue
        heights = []
        for df in DATAFLOW_ORDER:
            pct_map, empty_pct = _to_percentages(per_df[df], drop_empty)
            heights.append(pct_map[shape])
            if shape == STACK_ORDER[0]:
                empty_pcts.append(empty_pct)
        bars = ax.bar(
            x, heights, bar_width,
            bottom=bottoms,
            label=SHAPE_LABELS[shape],
            color=SHAPE_COLORS[shape],
            hatch=SHAPE_HATCHES[shape],
            edgecolor="#404040",
            linewidth=0.8,
        )
        # Annotate each segment with its percentage if it's big enough to fit.
        for b, h in zip(bars, heights):
            if h >= 4.0:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_y() + h / 2,
                    f"{h:.1f}%",
                    ha="center", va="center",
                    fontsize=9, color="#202020",
                )
        bottoms += np.array(heights)

    # Y-axis 0-100
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(DATAFLOW_ORDER)
    ax.set_xlabel("Dataflow Architecture")
    ax.set_ylabel("Percentage of Faults (%)")
    ax.set_title(title)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.4, color="#cccccc")

    # When dropping empty, annotate above each bar.
    if drop_empty:
        for xi, df in enumerate(DATAFLOW_ORDER):
            ax.text(
                xi, 102.0,
                f"(empty: {empty_pcts[xi]:.1f}%)",
                ha="center", va="bottom",
                fontsize=8, color="#606060", style="italic",
            )

    ax.legend(title="Pattern Topology", loc="center left",
              bbox_to_anchor=(1.02, 0.5), frameon=True, framealpha=0.95)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"wrote {out_path}")


def main(argv: list[str] | None = None) -> int:
    args = _build_args().parse_args(argv)
    per_df = _load_per_df(args.csv)
    if not per_df:
        print(f"no rows in {args.csv}")
        return 2
    _render(per_df, args.out, args.title,
            drop_empty=args.normalize_no_empty)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
