"""Single-event multi-register injection on the RTL.

One event happens at one cycle and may corrupt several registers, in one PE or
in several: an XOR mask per register (multiple-cell upsets between neighbouring
flip-flops, several bits of one register) and, per PE, a replacement of the
incoming operand wire (a single-event transient that the multiplier reads and
the forwarding register latches in the same cycle).

The RTL is ``rtl/sa/sa_<df>_mfault.v``, which defines the same module name and
ports as ``sa_<df>_faulty.v``, so the existing testbenches and the stimulus
layout of ``empirical.py`` are reused unchanged. The event is passed through six
``mf_*.mem`` files written next to the stimulus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from ..memfile import read_int32_matrix_decimal, write_int8_matrix_mem
from ..sa_runner import RTL_DIR, compile_simulation, mul_sources
from .empirical import _DATAFLOWS, _run_vvp
from .routing import TileDims

IN_BITS = 8
ACC_BITS = 32


@dataclass(frozen=True)
class Strike:
    """What one event does to one PE. Masks are XOR masks on the stored bits.

    ``m0``/``m1`` act on the PE's first and second operand registers in the
    ``Register`` order (INPUT, WEIGHT), ``m2`` on the accumulator. ``wire`` is
    0 (input-side wire) or 1 (weight-side wire) and ``value`` is what that wire
    carries during the event cycle; ``wire=None`` leaves the wires alone.
    """
    pe_r: int
    pe_c: int
    m0: int = 0
    m1: int = 0
    m2: int = 0
    wire: int | None = None
    value: int = 0


@dataclass(frozen=True)
class Event:
    cycle: int
    strikes: tuple[Strike, ...] = field(default_factory=tuple)


_MF_SOURCES = {
    "WS": ("pe_ws_mfault.v", "sa_ws_mfault.v"),
    "IS": ("pe_is_mfault.v", "sa_is_mfault.v"),
    "OS": ("pe_os_mfault.v", "sa_os_mfault.v"),
}

_COMPILE_CACHE: dict[tuple[str, int, int, int], Path] = {}


def _compile(dataflow: str, tile: TileDims, work_dir: Path) -> Path:
    spec = _DATAFLOWS[dataflow]
    tval = spec.tile_value_from_dims(tile)
    key = (dataflow, tile.pe_rows, tile.pe_cols, tval)
    hit = _COMPILE_CACHE.get(key)
    if hit is not None and hit.exists():
        return hit
    pe_file, sa_file = _MF_SOURCES[dataflow]
    sources = [*mul_sources(), RTL_DIR / "pe" / pe_file, RTL_DIR / "sa" / sa_file, spec.tb_file]
    sim_bin = compile_simulation(
        sources=sources,
        top_module=spec.top_module,
        work_dir=work_dir / f"_mfcompile_{dataflow}_{tile.pe_rows}x{tile.pe_cols}_t{tval}",
        parameters={"PE_ROWS": tile.pe_rows, "PE_COLS": tile.pe_cols, spec.tile_param: tval},
    )
    _COMPILE_CACHE[key] = sim_bin
    return sim_bin


def _hex_lines(values: Iterable[int], bits: int) -> str:
    mask = (1 << bits) - 1
    width = (bits + 3) // 4
    return "".join(f"{int(v) & mask:0{width}x}\n" for v in values)


def write_event_files(work_dir: Path, tile: TileDims, event: Event | None) -> None:
    """Write the six ``mf_*.mem`` files (all zero when ``event`` is None)."""
    npe = tile.pe_rows * tile.pe_cols
    m0 = np.zeros(npe, np.int64)
    m1 = np.zeros(npe, np.int64)
    m2 = np.zeros(npe, np.int64)
    sen = np.zeros(npe, np.int64)
    s0 = np.zeros(npe, np.int64)
    s1 = np.zeros(npe, np.int64)
    for s in (event.strikes if event is not None else ()):
        if not (0 <= s.pe_r < tile.pe_rows and 0 <= s.pe_c < tile.pe_cols):
            raise ValueError(f"strike outside the array: {s}")
        p = s.pe_r * tile.pe_cols + s.pe_c
        m0[p] ^= s.m0
        m1[p] ^= s.m1
        m2[p] ^= s.m2
        if s.wire is not None:
            if s.wire not in (0, 1):
                raise ValueError(f"wire must be 0 or 1: {s}")
            sen[p] |= 1 << s.wire
            if s.wire == 0:
                s0[p] = s.value
            else:
                s1[p] = s.value
    (work_dir / "mf_m0.mem").write_text(_hex_lines(m0, IN_BITS))
    (work_dir / "mf_m1.mem").write_text(_hex_lines(m1, IN_BITS))
    (work_dir / "mf_m2.mem").write_text(_hex_lines(m2, ACC_BITS))
    (work_dir / "mf_sen.mem").write_text(_hex_lines(sen, 4))
    (work_dir / "mf_s0.mem").write_text(_hex_lines(s0, IN_BITS))
    (work_dir / "mf_s1.mem").write_text(_hex_lines(s1, IN_BITS))


def run_event(
    dataflow: str,
    tile: TileDims,
    A: np.ndarray,
    B: np.ndarray,
    work_dir: Path,
    event: Event | None,
) -> np.ndarray:
    """One simulation of the multi-register array; ``event=None`` is the golden run."""
    if dataflow not in _MF_SOURCES:
        raise ValueError(f"unknown dataflow {dataflow!r}")
    spec = _DATAFLOWS[dataflow]
    work_dir.mkdir(parents=True, exist_ok=True)
    write_int8_matrix_mem(work_dir / "inputs.mem", A)
    write_int8_matrix_mem(work_dir / "weights.mem", B)
    write_event_files(work_dir, tile, event)
    sim_bin = _compile(dataflow, tile, work_dir)
    plus = ("+INJECT_EN=0",) if event is None else ("+INJECT_EN=1", f"+INJECT_CYCLE={event.cycle}")
    _run_vvp(sim_bin, work_dir=work_dir, plusargs=plus)
    return read_int32_matrix_decimal(
        work_dir / "output.txt",
        (spec.out_rows_from_tile(tile), spec.out_cols_from_tile(tile)),
    )
