"""Thin wrapper around iverilog + vvp for Phase 1 SA simulations.

Compile and run are exposed separately so that tiled GEMM dispatchers can
compile a binary once per (PE_ROWS, PE_COLS, M_TILE) config and reuse it
across K/N-tile passes; otherwise iverilog would re-compile per pass.

Each call creates / receives a working directory; legacy pitfall 6 requires
PID-scoped scratch so that parallel iverilog workers do not clobber each
other's `a.out` or `dump.vcd`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PHASE1_ROOT = Path(__file__).resolve().parent.parent
RTL_DIR = PHASE1_ROOT / "rtl"
TB_DIR = PHASE1_ROOT / "tb"
TMP_WORKERS = PHASE1_ROOT / "tmp_workers"


def mul_sources() -> list[Path]:
    """The multiplier files compiled into every PE.

    ``PE_MUL_SOURCES``, a path-separated list, replaces the exact multiplier with
    another implementation of the same ``pe_mul`` module, such as an approximate
    multiplier. It is read when
    this module is imported, so a job sets it before python starts.
    """
    env = os.environ.get("PE_MUL_SOURCES", "")
    paths = [Path(p.strip()) for p in env.split(os.pathsep) if p.strip()]
    return paths or [RTL_DIR / "pe" / "pe_mul_exact.v"]


@dataclass
class SimResult:
    stdout: str
    stderr: str
    work_dir: Path


def _which(prog: str) -> str:
    p = shutil.which(prog)
    if p is None:
        raise FileNotFoundError(
            f"{prog!r} not found on PATH. Install iverilog "
            "(macOS: `brew install icarus-verilog`)."
        )
    return p


def _default_work_dir() -> Path:
    TMP_WORKERS.mkdir(parents=True, exist_ok=True)
    wd = TMP_WORKERS / f"job_{os.getpid()}"
    wd.mkdir(parents=True, exist_ok=True)
    return wd


def compile_simulation(
    sources: Iterable[Path],
    top_module: str,
    work_dir: Path | None = None,
    parameters: dict[str, int] | None = None,
    bin_name: str = "a.out",
    timeout_sec: float = 60.0,
) -> Path:
    """Compile a Verilog testbench into a vvp binary; do not run.

    Returns the path of the compiled binary.
    """
    iverilog = _which("iverilog")
    if work_dir is None:
        work_dir = _default_work_dir()
    else:
        work_dir.mkdir(parents=True, exist_ok=True)

    sim_bin = work_dir / bin_name
    cmd = [
        iverilog,
        "-g2012",
        "-o", str(sim_bin),
        "-s", top_module,
    ]
    for name, value in (parameters or {}).items():
        cmd.extend(["-P", f"{top_module}.{name}={value}"])
    cmd.extend(str(s) for s in sources)

    proc = subprocess.run(
        cmd, capture_output=True, text=True, cwd=work_dir, timeout=timeout_sec
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "iverilog compile failed\n"
            f"  cmd: {' '.join(cmd)}\n"
            f"  stdout: {proc.stdout}\n"
            f"  stderr: {proc.stderr}"
        )
    return sim_bin


def run_compiled(
    sim_bin: Path,
    work_dir: Path,
    timeout_sec: float = 60.0,
    vcd_path: Path | None = None,
) -> SimResult:
    """Run a previously compiled vvp binary inside `work_dir`.

    The cwd is set to `work_dir` so that any $readmemh / $fopen the
    testbench performs picks up relative paths from there. Side-effect-y
    inputs (e.g. weights.mem) must be written into work_dir before calling.

    If `vcd_path` is given, vvp is launched with `+VCD=<path>` and the
    testbench's gated `$dumpvars` block produces a VCD trace at that path.
    Without `vcd_path`, no dump is produced (Gate 1-6 default).
    """
    vvp = _which("vvp")
    work_dir.mkdir(parents=True, exist_ok=True)

    cmd = [vvp, str(sim_bin)]
    if vcd_path is not None:
        cmd.append(f"+VCD={vcd_path}")

    run = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=work_dir,
        timeout=timeout_sec,
    )
    if run.returncode != 0:
        raise RuntimeError(
            "vvp simulation failed\n"
            f"  bin: {sim_bin}\n  cwd: {work_dir}\n"
            f"  stdout: {run.stdout}\n  stderr: {run.stderr}"
        )
    return SimResult(stdout=run.stdout, stderr=run.stderr, work_dir=work_dir)


def run_simulation(
    sources: Iterable[Path],
    top_module: str,
    work_dir: Path | None = None,
    parameters: dict[str, int] | None = None,
    timeout_sec: float = 60.0,
) -> SimResult:
    """Compile + run a Verilog simulation in a single call."""
    if work_dir is None:
        work_dir = _default_work_dir()
    else:
        work_dir.mkdir(parents=True, exist_ok=True)
    sim_bin = compile_simulation(
        sources=sources,
        top_module=top_module,
        work_dir=work_dir,
        parameters=parameters,
        timeout_sec=timeout_sec,
    )
    return run_compiled(sim_bin, work_dir=work_dir, timeout_sec=timeout_sec)
