"""Minimal pure-Python VCD reader for Algorithm 1.

The Phase 1 testbenches (tb_sa_*.v) emit a standard Icarus Verilog VCD when
launched with `+VCD=<path>`. This module reads that file and yields a
snapshot of named signals at every rising edge of a chosen clock signal.

Scope: only the subset of VCD we actually use is supported (scalar + binary
vector value changes, `$scope` / `$upscope` / `$var` / `$enddefinitions`).
Reals (`r...`) and strings (`s...`) are ignored. Values are returned as
**unsigned** integers; the active-cycle check (`value != 0`) is sign-
agnostic, so callers don't have to think about width sign-extension.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class VCDSignal:
    vcd_id: str
    name: str
    path: str      # full hierarchical dotted path (e.g. "tb_sa_ws.dut.g_row[0].g_col[0].pe_inst.w_reg")
    width: int


def _decode_value(token: str) -> int:
    """Decode one VCD value token into an unsigned int.

    Accepts:
      - scalar '0' / '1' / 'x' / 'z'
      - vector 'b<bits>' (bits ∈ {0,1,x,z}, x/z folded to 0)
    """
    if not token:
        return 0
    if token[0] == 'b' or token[0] == 'B':
        bits = token[1:]
    elif token[0] in ('r', 'R', 's', 'S'):
        return 0
    else:
        bits = token[0]
    if not bits:
        return 0
    # Fold x/z to 0 — they should not appear in our deterministic testbenches.
    bits = bits.translate(str.maketrans('xzXZ', '0000'))
    return int(bits, 2) if bits else 0


def _parse_header(f) -> tuple[dict[str, VCDSignal], dict[str, int]]:
    """Walk `$scope` / `$var` / `$upscope` until `$enddefinitions`.

    Returns:
      path -> VCDSignal
      vcd_id -> width (used for completeness; not strictly needed by callers).
    """
    path_stack: list[str] = []
    by_path: dict[str, VCDSignal] = {}
    widths: dict[str, int] = {}
    for raw in f:
        line = raw.strip()
        if not line:
            continue
        if line.startswith('$scope'):
            parts = line.split()
            # $scope <type> <name> $end
            if len(parts) >= 3:
                path_stack.append(parts[2])
        elif line.startswith('$upscope'):
            if path_stack:
                path_stack.pop()
        elif line.startswith('$var'):
            # $var <type> <width> <id> <name> [bit_range] $end
            parts = line.split()
            width = int(parts[2])
            vid = parts[3]
            name = parts[4]
            full_path = '.'.join(path_stack + [name])
            sig = VCDSignal(vcd_id=vid, name=name, path=full_path, width=width)
            by_path[full_path] = sig
            widths[vid] = width
        elif line.startswith('$enddefinitions'):
            return by_path, widths
    return by_path, widths


def parse_header(vcd_path: Path) -> dict[str, VCDSignal]:
    """Public helper: return the path→VCDSignal table for a VCD file.

    Useful for discovery (listing what signals are available, sanity-checking
    a path before iterating posedges).
    """
    with vcd_path.open() as f:
        by_path, _ = _parse_header(f)
    return by_path


def iter_posedge_snapshots(
    vcd_path: Path,
    clk_path: str,
    signal_paths: list[str],
) -> Iterator[tuple[int, dict[str, int]]]:
    """Stream `(cycle_idx, snapshot)` pairs for every rising edge of `clk_path`.

    `cycle_idx` is 1 for the first posedge encountered after time 0, 2 for the
    second, and so on.

    `snapshot[p]` is the **pre-edge** unsigned integer value of signal `p` at
    that posedge — i.e. the value driven into the always-block sampler, NOT
    the value committed by the same posedge. This matters for wires that are
    fed from a register one stage upstream (e.g. PE(r,c+1).a_in in WS, which
    equals PE(r,c).a_reg): at the time of posedge T those wires update **at**
    time T, so the post-edge VCD record holds next cycle's value, whereas the
    MAC at posedge T uses the pre-edge value (from posedge T−1).

    Implementation: at every `#T` boundary, save the current state as
    `pending`; apply the value changes inside time T; when the NEXT `#`
    boundary (or EOF) closes the block, check whether clk transitioned 0→1
    inside the block and, if yes, yield the pre-block (`pending`) snapshot.

    Signals listed in `signal_paths` that do not exist in the VCD are silently
    omitted from the snapshot — useful when a probe path is dataflow-dependent
    and a caller iterates over all three dataflows.
    """
    with vcd_path.open() as f:
        by_path, widths = _parse_header(f)

        if clk_path not in by_path:
            raise KeyError(
                f"clk path {clk_path!r} not in VCD header. "
                f"Some available signals: {list(by_path)[:8]}..."
            )

        clk_id = by_path[clk_path].vcd_id
        id_to_path: dict[str, str] = {clk_id: clk_path}
        ids_to_track: set[str] = {clk_id}
        for p in signal_paths:
            if p in by_path:
                vid = by_path[p].vcd_id
                id_to_path[vid] = p
                ids_to_track.add(vid)

        current: dict[str, int] = {vid: 0 for vid in ids_to_track}
        prev_clk = 0
        cycle = 0
        in_time_block = False
        pending: dict[str, int] = {}

        def take_snapshot() -> dict[str, int]:
            return {
                id_to_path[vid]: current[vid]
                for vid in ids_to_track
                if id_to_path[vid] != clk_path
            }

        for raw in f:
            line = raw.strip()
            if not line:
                continue
            c0 = line[0]
            if c0 == '#':
                # Closing the previous time block (if any).
                if in_time_block:
                    clk_now = current[clk_id]
                    if clk_now == 1 and prev_clk == 0:
                        cycle += 1
                        yield (cycle, pending)
                    prev_clk = clk_now
                # Opening the new time block. Capture pre-block state.
                pending = take_snapshot()
                in_time_block = True
            elif c0 in ('0', '1', 'x', 'z', 'X', 'Z'):
                vid = line[1:]
                if vid in ids_to_track:
                    current[vid] = 1 if c0 == '1' else 0
            elif c0 == 'b' or c0 == 'B':
                parts = line.split()
                if len(parts) >= 2:
                    vid = parts[1]
                    if vid in ids_to_track:
                        current[vid] = _decode_value(parts[0])
            elif c0 == 'r' or c0 == 'R' or c0 == 's' or c0 == 'S':
                pass
            elif c0 == '$':
                pass

        # EOF: finalize the last open time block.
        if in_time_block:
            clk_now = current[clk_id]
            if clk_now == 1 and prev_clk == 0:
                cycle += 1
                yield (cycle, pending)
