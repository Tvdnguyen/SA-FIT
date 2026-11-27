"""Empirical tile-mask: run the faulty SA RTL, diff against the golden SA,
report the corrupted (i, j) cells on the GEMM output tile.

This is the *RTL* path for proposal §3.1.2's Algorithm 2 step 1; the
analytical counterpart lives in `routing.py`. Gate 11 asserts the two paths
return identical masks under random non-zero INT8 stimulus.

Per legacy pitfall 6, each call runs in its own PID-scoped scratch dir so
parallel workers cannot corrupt each other's `a.out` / mem files. Compile
is cached per (dataflow, PE_ROWS, PE_COLS, tile) tuple to amortize the
iverilog overhead across many (PE, register, cycle) injections that share
the same SA configuration.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from ..memfile import read_int32_matrix_decimal, write_int8_matrix_mem
from ..sa_runner import RTL_DIR, TB_DIR, _which, compile_simulation, mul_sources
from .routing import Register, TileDims


# ---------- per-dataflow stimulus packers ----------------------------------


@dataclass(frozen=True)
class _DataflowSpec:
    """RTL artifacts + tile-shape conventions per dataflow."""
    top_module: str
    rtl_sources: tuple[Path, ...]
    tb_file: Path
    # output tile shape: (rows, cols)
    out_rows_from_tile: callable  # TileDims -> int
    out_cols_from_tile: callable  # TileDims -> int
    # tile-size param name on the testbench (M_TILE / N_TILE / K_TILE)
    tile_param: str
    # tile-size value (derived from TileDims)
    tile_value_from_dims: callable  # TileDims -> int


_DATAFLOWS: dict[str, _DataflowSpec] = {
    "WS": _DataflowSpec(
        top_module="tb_sa_ws_faulty",
        rtl_sources=(*mul_sources(),
                     RTL_DIR / "pe" / "pe_ws_faulty.v",
                     RTL_DIR / "sa" / "sa_ws_faulty.v"),
        tb_file=TB_DIR / "tb_sa_ws_faulty.v",
        out_rows_from_tile=lambda t: t.m_tile,
        out_cols_from_tile=lambda t: t.pe_cols,
        tile_param="M_TILE",
        tile_value_from_dims=lambda t: t.m_tile,
    ),
    "IS": _DataflowSpec(
        top_module="tb_sa_is_faulty",
        rtl_sources=(*mul_sources(),
                     RTL_DIR / "pe" / "pe_is_faulty.v",
                     RTL_DIR / "sa" / "sa_is_faulty.v"),
        tb_file=TB_DIR / "tb_sa_is_faulty.v",
        out_rows_from_tile=lambda t: t.pe_rows,
        out_cols_from_tile=lambda t: t.n_tile,
        tile_param="N_TILE",
        tile_value_from_dims=lambda t: t.n_tile,
    ),
    "OS": _DataflowSpec(
        top_module="tb_sa_os_faulty",
        rtl_sources=(*mul_sources(),
                     RTL_DIR / "pe" / "pe_os_faulty.v",
                     RTL_DIR / "sa" / "sa_os_faulty.v"),
        tb_file=TB_DIR / "tb_sa_os_faulty.v",
        out_rows_from_tile=lambda t: t.pe_rows,
        out_cols_from_tile=lambda t: t.pe_cols,
        tile_param="K_TILE",
        tile_value_from_dims=lambda t: t.k_tile,
    ),
}


def _stimulus_shapes(dataflow: str, tile: TileDims) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return (A_shape, B_shape) for the dataflow's .mem files.

    These match the row-major flat layout each tb_sa_*_faulty.v expects:
      WS: weights.mem packs B[r,c] row-major; inputs.mem packs A[m,k] row-major
           where the per-row PE-row index is k. So in_file is M_TILE×PE_ROWS.
      IS: inputs.mem  = A[r,c] (PE_ROWS×PE_COLS) preloaded; weights.mem =
          B[c,j] (PE_COLS×N_TILE) streamed.
      OS: inputs.mem  = A[r,k] (PE_ROWS×K_TILE) streamed left-right;
          weights.mem = B[k,c] (K_TILE×PE_COLS) streamed top-down.
    """
    if dataflow == "WS":
        return (tile.m_tile, tile.pe_rows), (tile.pe_rows, tile.pe_cols)
    if dataflow == "IS":
        return (tile.pe_rows, tile.pe_cols), (tile.pe_cols, tile.n_tile)
    if dataflow == "OS":
        return (tile.pe_rows, tile.k_tile), (tile.k_tile, tile.pe_cols)
    raise ValueError(f"unknown dataflow {dataflow!r}")


def random_nonzero_int8(
    shape: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Random INT8 with no zeros (legacy pitfall 2)."""
    out = rng.integers(low=-128, high=128, size=shape, dtype=np.int64)
    while np.any(out == 0):
        z = (out == 0)
        out[z] = rng.integers(low=-128, high=128, size=int(z.sum()), dtype=np.int64)
    return out.astype(np.int8)


# ---------- compile cache --------------------------------------------------


_COMPILE_CACHE: dict[tuple[str, int, int, int], Path] = {}


def _cached_compile(
    dataflow: str,
    pe_rows: int,
    pe_cols: int,
    tile_value: int,
    work_dir: Path,
) -> Path:
    """Return path to a compiled vvp binary for this (dataflow, dims) combo.

    The binary is recompiled if `tile_value` (M_TILE/N_TILE/K_TILE) changes,
    since it's a Verilog parameter override and the testbench's memory
    arrays are sized by it.
    """
    key = (dataflow, pe_rows, pe_cols, tile_value)
    cached = _COMPILE_CACHE.get(key)
    if cached is not None and cached.exists():
        return cached

    spec = _DATAFLOWS[dataflow]
    sources = list(spec.rtl_sources) + [spec.tb_file]
    compile_dir = work_dir / f"_compile_{dataflow}_{pe_rows}x{pe_cols}_t{tile_value}"
    sim_bin = compile_simulation(
        sources=sources,
        top_module=spec.top_module,
        work_dir=compile_dir,
        parameters={
            "PE_ROWS": pe_rows,
            "PE_COLS": pe_cols,
            spec.tile_param: tile_value,
        },
    )
    _COMPILE_CACHE[key] = sim_bin
    return sim_bin


# ---------- golden-output cache --------------------------------------------
#
# The golden run is a pure function of (dataflow, tile, A, B): it does not see
# pe_r / pe_c / register / cycle, which are exactly the fields that vary across
# the tasks of one SA pass. Since a layer has a handful of passes and millions of
# tasks, re-simulating golden per task doubled the campaign's simulator time for
# nothing -- measured at 2 vvp calls per task, 92-95% of the total runtime
# (speed/profile_task_cost.py). Memoizing it removes ~half of that.
#
# Cache correctness: identical binary + identical .mem files => identical
# output.txt, iverilog being deterministic. The faulty run is NEVER cached (its
# key would have to include the injection tuple, and there is no reuse anyway).
# This is a pure speed change: AP4 still holds, the golden model is untouched.

_GOLDEN_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_GOLDEN_CACHE_MAX = int(os.environ.get("PHASE1_GOLDEN_CACHE", "128"))
_GOLDEN_STATS = {"hit": 0, "miss": 0}


def _golden_key(dataflow: str, tile: TileDims, A: np.ndarray, B: np.ndarray):
    return (
        dataflow, tile.pe_rows, tile.pe_cols,
        tile.m_tile, tile.n_tile, tile.k_tile,
        hashlib.blake2b(A.tobytes(), digest_size=16).digest(),
        hashlib.blake2b(B.tobytes(), digest_size=16).digest(),
    )


def golden_cache_stats() -> dict[str, int]:
    """Hit/miss counters — surfaced by shard_runner so a campaign log records
    the achieved reuse rather than assuming it."""
    return dict(_GOLDEN_STATS, size=len(_GOLDEN_CACHE))


# ---------- core runner ----------------------------------------------------


def _run_vvp(
    sim_bin: Path,
    work_dir: Path,
    plusargs: Iterable[str] = (),
    timeout_sec: float = 60.0,
) -> str:
    """Run vvp with arbitrary plusargs (extends sa_runner.run_compiled)."""
    vvp = _which("vvp")
    cmd = [vvp, str(sim_bin), *plusargs]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, cwd=work_dir, timeout=timeout_sec
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"vvp failed (bin={sim_bin}, cwd={work_dir})\n"
            f"  stdout: {proc.stdout}\n  stderr: {proc.stderr}"
        )
    return proc.stdout


def _run_one(
    dataflow: str,
    tile: TileDims,
    A: np.ndarray,
    B: np.ndarray,
    work_dir: Path,
    inject_plusargs: Iterable[str],
) -> np.ndarray:
    """Run ONE faulty-SA simulation (golden if inject_enable=0) and return
    the parsed output tile as INT32 ndarray.
    """
    spec = _DATAFLOWS[dataflow]
    work_dir.mkdir(parents=True, exist_ok=True)

    if dataflow == "WS":
        write_int8_matrix_mem(work_dir / "weights.mem", B)
        write_int8_matrix_mem(work_dir / "inputs.mem",  A)
    elif dataflow == "IS":
        write_int8_matrix_mem(work_dir / "inputs.mem",  A)
        write_int8_matrix_mem(work_dir / "weights.mem", B)
    else:  # OS
        write_int8_matrix_mem(work_dir / "inputs.mem",  A)
        write_int8_matrix_mem(work_dir / "weights.mem", B)

    sim_bin = _cached_compile(
        dataflow, tile.pe_rows, tile.pe_cols,
        spec.tile_value_from_dims(tile),
        work_dir,
    )
    _run_vvp(sim_bin, work_dir=work_dir, plusargs=inject_plusargs)

    out_rows = spec.out_rows_from_tile(tile)
    out_cols = spec.out_cols_from_tile(tile)
    return read_int32_matrix_decimal(work_dir / "output.txt", (out_rows, out_cols))


def empirical_tile_mask(
    dataflow: str,
    pe_r: int,
    pe_c: int,
    register: Register | int,
    cycle: int,
    tile: TileDims,
    A: np.ndarray,
    B: np.ndarray,
    work_dir: Path,
) -> set[tuple[int, int]]:
    """Run golden and faulty SA, return {(i,j)} where they differ.

    Parameters
    ----------
    A, B : int8 stimulus matrices, shapes determined by the dataflow.
    work_dir : scratch root for the compile-cache and run-time .mem/output.txt.
               Two subdirs are used: work_dir/golden and work_dir/faulty.

    The same compile binary is reused for both runs; only the plusargs
    differ (inject_enable=0 for golden, =1 for faulty).
    """
    if dataflow not in _DATAFLOWS:
        raise ValueError(f"unknown dataflow {dataflow!r}")
    if not isinstance(register, Register):
        register = Register(int(register))

    exp_A_shape, exp_B_shape = _stimulus_shapes(dataflow, tile)
    if A.shape != exp_A_shape:
        raise ValueError(f"A.shape={A.shape}, expected {exp_A_shape} for {dataflow}")
    if B.shape != exp_B_shape:
        raise ValueError(f"B.shape={B.shape}, expected {exp_B_shape} for {dataflow}")
    if A.dtype != np.int8 or B.dtype != np.int8:
        raise TypeError("A and B must be int8")

    golden_dir = work_dir / "golden"
    faulty_dir = work_dir / "faulty"

    # Golden depends only on (dataflow, tile, A, B) — see the cache note above.
    key = _golden_key(dataflow, tile, A, B)
    cached = _GOLDEN_CACHE.get(key)
    if cached is not None:
        _GOLDEN_CACHE.move_to_end(key)
        _GOLDEN_STATS["hit"] += 1
        O_gold = cached
    else:
        _GOLDEN_STATS["miss"] += 1
        O_gold = _run_one(dataflow, tile, A, B, golden_dir,
                          inject_plusargs=("+INJECT_EN=0",))
        O_gold.flags.writeable = False
        _GOLDEN_CACHE[key] = O_gold
        if len(_GOLDEN_CACHE) > _GOLDEN_CACHE_MAX:
            _GOLDEN_CACHE.popitem(last=False)
    O_falt = _run_one(dataflow, tile, A, B, faulty_dir,
                      inject_plusargs=(
                          "+INJECT_EN=1",
                          f"+INJECT_CYCLE={cycle}",
                          f"+INJECT_PE_R={pe_r}",
                          f"+INJECT_PE_C={pe_c}",
                          f"+INJECT_REG={int(register)}",
                      ))

    diff = np.argwhere(O_gold != O_falt)
    return {(int(i), int(j)) for i, j in diff}


def default_work_dir(suffix: str = "gate11") -> Path:
    """PID-scoped scratch dir under phase1_fault_library/tmp_workers/."""
    root = Path(__file__).resolve().parents[2] / "tmp_workers"
    root.mkdir(parents=True, exist_ok=True)
    wd = root / f"{suffix}_{os.getpid()}"
    wd.mkdir(parents=True, exist_ok=True)
    return wd
