"""Gate 1 — WS PE multiplies + accumulates correctly cycle-by-cycle.

This is the smallest possible verification step: drive one PE with a hand
sequence and confirm the registered outputs match values derived by hand.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from phase1.sa_runner import RTL_DIR, TB_DIR, run_simulation


EXPECTED_WS_PE_SEQUENCE = [
    # (step, a_out, psum_out)
    (1, 0, 0),         # load w=5 -> regs cleared
    (2, 3, 15),        # 3 * 5 + 0
    (3, -2, 0),        # -2 * 5 + 10
    (4, 7, 135),       # 7 * 5 + 100
    (5, 0, 0),         # load w=-3 -> regs cleared
    (6, 10, 170),      # 10 * -3 + 200
    (7, -1, -47),      # -1 * -3 + -50
    (8, 127, -681),    # 127 * -3 + -300 = -381 - 300
    (9, -128, 1384),   # -128 * -3 + 1000 = 384 + 1000
]


def _parse_steps(stdout: str) -> list[tuple[int, int, int]]:
    out = []
    pat = re.compile(r"STEP\s+(\d+)\s+a_out=(-?\d+)\s+psum_out=(-?\d+)")
    for line in stdout.splitlines():
        m = pat.search(line)
        if m:
            out.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return out


def test_gate1_pe_ws_unit(tmp_path: Path):
    sources = [
        RTL_DIR / "pe" / "pe_mul_exact.v",
        RTL_DIR / "pe" / "pe_ws.v",
        TB_DIR / "tb_pe_ws.v",
    ]
    result = run_simulation(sources=sources, top_module="tb_pe_ws", work_dir=tmp_path)
    got = _parse_steps(result.stdout)

    assert got, (
        "No STEP lines parsed from vvp stdout. Raw stdout:\n"
        f"{result.stdout}\n--- stderr ---\n{result.stderr}"
    )

    if got != EXPECTED_WS_PE_SEQUENCE:
        # Show the first mismatch with full context.
        diffs = []
        n = max(len(got), len(EXPECTED_WS_PE_SEQUENCE))
        for i in range(n):
            g = got[i] if i < len(got) else None
            e = EXPECTED_WS_PE_SEQUENCE[i] if i < len(EXPECTED_WS_PE_SEQUENCE) else None
            if g != e:
                diffs.append(f"  step idx {i}: got={g} expected={e}")
        pytest.fail(
            "WS PE output sequence mismatch:\n"
            + "\n".join(diffs)
            + f"\n\nFull stdout:\n{result.stdout}"
        )
