"""Simulation backend for fv_gemm: one pass of the FPGA design (fv_top) in Icarus Verilog.

It executes the same bus program as the board, through tb_fv.v, so a replay run
with this backend is a dry run of the board replay on the gated RTL of the
FPGA design. Speed only (iverilog, vvp).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np

import fv_pack as fp

FV_ROOT = Path(__file__).resolve().parent.parent
DF_CODE = {"WS": 0, "IS": 1, "OS": 2}


class TbBackend:
    def __init__(self, work: Path, phase1_root: Path | None = None, depth: int = 512):
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.p1 = Path(phase1_root or os.environ.get("PHASE1_ROOT", FV_ROOT.parent / "phase1_fault_library"))
        self.depth = depth
        self.bins: dict[tuple[str, int], Path] = {}
        self.passes = 0

    def _compile(self, df: str, pe: int) -> Path:
        key = (df, pe)
        if key not in self.bins:
            out = self.work / f"sim_{df}_{pe}"
            out.mkdir(exist_ok=True)
            pe_dir = self.p1 / "rtl" / "pe"
            src = [pe_dir / "pe_mul_exact.v", pe_dir / "pe_ws_mfault.v", pe_dir / "pe_is_mfault.v",
                   pe_dir / "pe_os_mfault.v", FV_ROOT / "rtl" / "fv_array.v", FV_ROOT / "rtl" / "fv_core.v",
                   FV_ROOT / "rtl" / "fv_top.v", FV_ROOT / "tb" / "tb_fv.v"]
            cmd = ["iverilog", "-g2012", "-o", str(out / "sim"), "-s", "tb_fv",
                   "-P", f"tb_fv.DF={DF_CODE[df]}", "-P", f"tb_fv.PE_ROWS={pe}",
                   "-P", f"tb_fv.PE_COLS={pe}", "-P", f"tb_fv.DEPTH={self.depth}", *map(str, src)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                raise RuntimeError(r.stdout + r.stderr)
            self.bins[key] = out / "sim"
        return self.bins[key]

    def run(self, df, A_sub, B_sub, rows, cols, upset=None):
        if rows != cols:
            raise ValueError("square arrays only")
        sim = self._compile(df, rows)
        w = self.work / "pass"
        w.mkdir(exist_ok=True)
        fp.write_program_file(w / "fv_prog.txt", fp.program(df, A_sub, B_sub, rows, cols, upset))
        r = subprocess.run(["vvp", str(sim), "+PROG=fv_prog.txt"], cwd=w, capture_output=True, text=True,
                           timeout=600)
        if r.returncode != 0 or "FV_DONE" not in r.stdout or "ERROR" in r.stdout:
            raise RuntimeError(r.stdout + r.stderr)
        words = [int(x, 16) for x in (w / "fv_out.txt").read_text().split()]
        self.passes += 1
        return fp.unpack_output(df, words, rows, cols, fp.tile_length(df, A_sub, B_sub))
