"""Gate 1 (OS dataflow) - OS PE accumulates a*b locally, cleared by `clear`.

OS PE math: psum_reg <= a_in * b_in + psum_reg  (no external psum_in port).
The expected sequence shows the running accumulator growing across cycles
and being zeroed by `clear`. Hand-computed.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from phase1.sa_runner import RTL_DIR, TB_DIR, run_simulation


EXPECTED_OS_PE_SEQUENCE = [
    # (step, a_out, b_out, psum_out)
    (1, 0, 0, 0),         # clear -> regs zeroed
    (2, 3, 2, 6),         # 3*2 + 0 = 6
    (3, 5, 4, 26),        # 5*4 + 6 = 26
    (4, -2, 3, 20),       # -2*3 + 26 = 20
    (5, 7, -10, -50),     # 7*-10 + 20 = -50
    (6, 0, 0, 0),         # clear -> regs zeroed
    (7, 10, 10, 100),     # 10*10 + 0 = 100
    (8, 127, 127, 16229), # 127*127 + 100 = 16229
    (9, -128, 127, -27),  # -128*127 + 16229 = -27
]


def _parse_steps(stdout: str) -> list[tuple[int, int, int, int]]:
    out = []
    pat = re.compile(r"STEP\s+(\d+)\s+a_out=(-?\d+)\s+b_out=(-?\d+)\s+psum_out=(-?\d+)")
    for line in stdout.splitlines():
        m = pat.search(line)
        if m:
            out.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    return out


def test_gate1_pe_os_unit(tmp_path: Path):
    sources = [
        RTL_DIR / "pe" / "pe_mul_exact.v",
        RTL_DIR / "pe" / "pe_os.v",
        TB_DIR / "tb_pe_os.v",
    ]
    result = run_simulation(sources=sources, top_module="tb_pe_os", work_dir=tmp_path)
    got = _parse_steps(result.stdout)

    assert got, (
        "No STEP lines parsed from vvp stdout. Raw stdout:\n"
        f"{result.stdout}\n--- stderr ---\n{result.stderr}"
    )

    if got != EXPECTED_OS_PE_SEQUENCE:
        diffs = []
        n = max(len(got), len(EXPECTED_OS_PE_SEQUENCE))
        for i in range(n):
            g = got[i] if i < len(got) else None
            e = EXPECTED_OS_PE_SEQUENCE[i] if i < len(EXPECTED_OS_PE_SEQUENCE) else None
            if g != e:
                diffs.append(f"  step idx {i}: got={g} expected={e}")
        pytest.fail(
            "OS PE output sequence mismatch:\n"
            + "\n".join(diffs)
            + f"\n\nFull stdout:\n{result.stdout}"
        )
