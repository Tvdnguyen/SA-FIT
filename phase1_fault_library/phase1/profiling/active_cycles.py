"""Per-dataflow active-cycle detector (Algorithm 1, proposal §3.1.1).

For each global execution cycle and each PE(r,c), decide whether the PE is
performing a "useful" MAC. The exact predicate depends on the dataflow's
stationary-register semantics:

  - WS:  active = (w_load == 0)  ∧ (a_in[r][c] != 0) ∧ (w_reg[r][c] != 0)
  - IS:  active = (in_load == 0) ∧ (in_reg[r][c] != 0) ∧ (w_in[r][c] != 0)
  - OS:  active = (clear   == 0) ∧ (a_in[r][c] != 0) ∧ (b_in[r][c] != 0)

The "operand != 0" half subsumes the proposal's "operand_is_not_zero_padding"
requirement because:
  - Foundation stimulus rule: random non-zero INT8 values (legacy pitfall 2).
  - Zero in any operand ⇒ either im2col zero-padding OR tile padding inserted
    by the dataflow plugin. Both are inactive by construction.

The "load/clear == 0" half handles the dataflow's setup cycle.

This module operates on already-dumped VCD files; it does **not** call
iverilog/vvp. The plugin matmul() produces VCDs when given vcd_dir.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..dataflows.base import DataflowPlugin
from .vcd_parser import iter_posedge_snapshots, parse_header
from .tmap import TMap


@dataclass(frozen=True)
class DataflowProbe:
    """Names + paths needed to evaluate active(r,c) for one dataflow."""

    name: str                       # 'WS' / 'IS' / 'OS'
    tb_module: str                  # 'tb_sa_ws' etc.
    gate_signal: str                # 'w_load' / 'in_load' / 'clear'
    pe_signal_a: str                # 'a_in' / 'in_reg' / 'a_in'
    pe_signal_b: str                # 'w_reg' / 'w_in' / 'b_in'

    @property
    def gate_path(self) -> str:
        return f"{self.tb_module}.{self.gate_signal}"

    def pe_path(self, signal: str, r: int, c: int) -> str:
        return f"{self.tb_module}.dut.g_row[{r}].g_col[{c}].pe_inst.{signal}"


PROBES: dict[str, DataflowProbe] = {
    "WS": DataflowProbe(
        name="WS",
        tb_module="tb_sa_ws",
        gate_signal="w_load",
        pe_signal_a="a_in",
        pe_signal_b="w_reg",
    ),
    "IS": DataflowProbe(
        name="IS",
        tb_module="tb_sa_is",
        gate_signal="in_load",
        pe_signal_a="in_reg",
        pe_signal_b="w_in",
    ),
    "OS": DataflowProbe(
        name="OS",
        tb_module="tb_sa_os",
        gate_signal="clear",
        pe_signal_a="a_in",
        pe_signal_b="b_in",
    ),
}


def _clk_path(probe: DataflowProbe) -> str:
    return f"{probe.tb_module}.clk"


def analyze_vcd(
    vcd_path: Path,
    dataflow: str,
    pe_rows: int,
    pe_cols: int,
    cycle_offset: int = 0,
) -> tuple[dict[tuple[int, int], list[int]], int]:
    """Scan one VCD, return per-PE list of globally-shifted active cycles.

    Returns (active_per_pe, n_local_cycles_observed). The caller accumulates
    cycle_offset = sum of prior n_local_cycles_observed across passes.
    """
    probe = PROBES[dataflow]

    # Build the full list of signal paths to probe.
    signal_paths: list[str] = [probe.gate_path]
    for r in range(pe_rows):
        for c in range(pe_cols):
            signal_paths.append(probe.pe_path(probe.pe_signal_a, r, c))
            signal_paths.append(probe.pe_path(probe.pe_signal_b, r, c))

    # Sanity-check that every path exists. (Catches dataflow / PE-size
    # mismatch early.)
    header = parse_header(vcd_path)
    missing = [p for p in signal_paths if p not in header]
    if missing:
        raise KeyError(
            f"{len(missing)} signals not found in VCD {vcd_path.name}. "
            f"First missing: {missing[:3]}"
        )

    active: dict[tuple[int, int], list[int]] = {}
    n_cycles = 0
    for local_cycle, snap in iter_posedge_snapshots(
        vcd_path, _clk_path(probe), signal_paths
    ):
        n_cycles = local_cycle  # monotonically increasing
        if snap[probe.gate_path] != 0:
            continue  # gate cycle (w_load / in_load / clear): inactive by definition
        for r in range(pe_rows):
            for c in range(pe_cols):
                a = snap.get(probe.pe_path(probe.pe_signal_a, r, c), 0)
                b = snap.get(probe.pe_path(probe.pe_signal_b, r, c), 0)
                if a != 0 and b != 0:
                    active.setdefault((r, c), []).append(
                        cycle_offset + local_cycle
                    )
    return active, n_cycles


def build_tmap(
    passes: list[Path],
    dataflow: str,
    pe_rows: int,
    pe_cols: int,
    meta: dict | None = None,
) -> TMap:
    """Stitch per-pass VCDs into a single TMap.

    `passes` is the ordered list of VCD paths. Pass k's local cycles are
    shifted by Σ_{j<k} n_cycles(j) so that global cycle indices are unique
    and monotonically increasing across the whole layer evaluation.
    """
    tmap = TMap(
        dataflow=dataflow,
        pe_rows=pe_rows,
        pe_cols=pe_cols,
        meta=dict(meta or {}),
    )
    cycle_offset = 0
    pass_cycle_counts: list[int] = []
    for vcd_path in passes:
        active, n_local = analyze_vcd(
            vcd_path,
            dataflow=dataflow,
            pe_rows=pe_rows,
            pe_cols=pe_cols,
            cycle_offset=cycle_offset,
        )
        for (r, c), cycles in active.items():
            tmap.active.setdefault((r, c), []).extend(cycles)
        cycle_offset += n_local
        pass_cycle_counts.append(n_local)
    tmap.meta.setdefault("pass_cycle_counts", pass_cycle_counts)
    tmap.meta.setdefault("total_cycles", cycle_offset)
    tmap.finalize()
    return tmap


def profile_matmul(
    A: np.ndarray,
    B: np.ndarray,
    dataflow: DataflowPlugin,
    pe_rows: int,
    pe_cols: int,
    work_dir: Path,
    meta: dict | None = None,
) -> tuple[np.ndarray, TMap]:
    """Run a tiled matmul with VCD enabled, then build the matching T_map.

    Convenience wrapper that combines:
      1. dataflow.matmul(..., vcd_dir=work_dir/"vcd") — produces pass_*.vcd
      2. build_tmap(passes, ...)                     — parses + stitches them

    Returns (C_sa, tmap). C_sa is the int32 GEMM output bit-exact identical to
    a plain `dataflow.matmul(...)` call (the +VCD plusarg only adds the dump
    side-effect; it does not change RTL behavior).
    """
    vcd_dir = work_dir / "vcd"
    C_sa = dataflow.matmul(
        A, B,
        pe_rows=pe_rows, pe_cols=pe_cols,
        work_dir=work_dir, vcd_dir=vcd_dir,
    )
    passes = sorted(vcd_dir.glob("pass_*.vcd"))
    full_meta = dict(meta or {})
    full_meta.setdefault("M", int(A.shape[0]))
    full_meta.setdefault("K", int(A.shape[1]))
    full_meta.setdefault("N", int(B.shape[1]))
    full_meta.setdefault("n_passes", len(passes))
    tmap = build_tmap(
        passes,
        dataflow=dataflow.name,
        pe_rows=pe_rows,
        pe_cols=pe_cols,
        meta=full_meta,
    )
    return C_sa, tmap
