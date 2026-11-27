"""Gate 1 (IS dataflow) — IS PE multiplies + accumulates correctly cycle-by-cycle.

Mirrors test_gate1_pe_unit.py (WS) with the stationary register switched from
weight to input. The expected sequence is identical because the underlying MAC
math is the same; only which operand is loaded changes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from phase1.sa_runner import RTL_DIR, TB_DIR, run_simulation


EXPECTED_IS_PE_SEQUENCE = [
    # (step, w_out, psum_out)
    (1, 0, 0),         # load in=5 -> regs cleared
    (2, 3, 15),        # 5 *  3 + 0
    (3, -2, 0),        # 5 * -2 + 10
    (4, 7, 135),       # 5 *  7 + 100
    (5, 0, 0),         # load in=-3 -> regs cleared
    (6, 10, 170),      # -3 *  10 + 200
    (7, -1, -47),      # -3 * -1 + -50
    (8, 127, -681),    # -3 *  127 + -300 = -381 - 300
    (9, -128, 1384),   # -3 * -128 + 1000 = 384 + 1000
]


def _parse_steps(stdout: str) -> list[tuple[int, int, int]]:
    out = []
    pat = re.compile(r"STEP\s+(\d+)\s+w_out=(-?\d+)\s+psum_out=(-?\d+)")
    for line in stdout.splitlines():
        m = pat.search(line)
        if m:
            out.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return out


def test_gate1_pe_is_unit(tmp_path: Path):
    sources = [
        RTL_DIR / "pe" / "pe_mul_exact.v",
        RTL_DIR / "pe" / "pe_is.v",
        TB_DIR / "tb_pe_is.v",
    ]
    result = run_simulation(sources=sources, top_module="tb_pe_is", work_dir=tmp_path)
    got = _parse_steps(result.stdout)

    assert got, (
        "No STEP lines parsed from vvp stdout. Raw stdout:\n"
        f"{result.stdout}\n--- stderr ---\n{result.stderr}"
    )

    if got != EXPECTED_IS_PE_SEQUENCE:
        diffs = []
        n = max(len(got), len(EXPECTED_IS_PE_SEQUENCE))
        for i in range(n):
            g = got[i] if i < len(got) else None
            e = EXPECTED_IS_PE_SEQUENCE[i] if i < len(EXPECTED_IS_PE_SEQUENCE) else None
            if g != e:
                diffs.append(f"  step idx {i}: got={g} expected={e}")
        pytest.fail(
            "IS PE output sequence mismatch:\n"
            + "\n".join(diffs)
            + f"\n\nFull stdout:\n{result.stdout}"
        )
