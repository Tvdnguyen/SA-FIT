"""Gate 9 — Faulty PE RTL (Algorithm 2 building block).

For each dataflow (WS / IS / OS) and each register (INPUT / WEIGHT / PSUM)
this test drives the faulty PE testbench through the same hand-picked
sequence used in Gate 1 and verifies:

  - With `+INJECT_EN=0`: every printed STEP line equals the golden Gate 1
    expected sequence (regression — the inject_* ports must NOT alter the
    PE's behavior when disabled).

  - With `+INJECT_EN=1 +INJECT_REG=R +INJECT_CYCLE=2 +INJECT_PE_R=0
    +INJECT_PE_C=0`: the divergence from the golden sequence at AND ONLY at
    the predicted steps matches `V_fault = V_gold ⊕ (1 << (Bw-1))`.

Fault model: storage-cell SEU per docs/seu_injection_guideline.md
(SEU-INJ-SPEC-2.1) R2/R6. One particle flips one bit of one register in one PE
at one cycle; the erroneous STORED value then persists until that register is
next written from a source independent of its own corrupted value. Hand-computed
predictions:

  - STREAMING registers (WS input a_reg, IS weight w_reg, OS input a_reg,
    OS weight b_reg, WS/IS psum_reg): rewritten from an independent upstream
    source every compute posedge, so the divergence is exactly one step. For
    the forwarded operands the PE's own MAC reads the live input, so psum is
    unchanged at the inject step.
  - HELD operands — REG_WEIGHT in WS (w_reg) and REG_INPUT in IS (in_reg):
    the flip is STORED and every remaining MAC of the tile consumes it, until
    the next w_load / in_load restores the register. In this stimulus that load
    is at step 5, so a strike at cycle 2 diverges at steps 2, 3 and 4.
    (This inverts the 2026-06-21 expectation; the old behaviour — divergence at
    the strike step alone — is the Single Event TRANSIENT idiom, R3/AP1.)
  - REG_PSUM in OS (held accumulator): a single MSB flip is baked ONCE into the
    local accumulator and rides the running sum until the next `clear`.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from phase1.sa_runner import RTL_DIR, TB_DIR, compile_simulation


REG_INPUT  = 0
REG_WEIGHT = 1
REG_PSUM   = 2

MSB_OPERAND = 1 << 7     # IN_BITS = 8  → flip bit 7
MSB_ACC     = 1 << 31    # ACC_BITS = 32 → flip bit 31


def _signed_after_xor(value: int, mask: int, bits: int) -> int:
    """Apply XOR mask and return the signed interpretation in `bits` bits."""
    unsigned = (value ^ mask) & ((1 << bits) - 1)
    if unsigned >= (1 << (bits - 1)):
        unsigned -= (1 << bits)
    return unsigned


def _int32(v: int) -> int:
    """Wrap a Python int into signed INT32 two's-complement (matches RTL)."""
    v &= 0xFFFFFFFF
    if v >= (1 << 31):
        v -= (1 << 32)
    return v


# ---------------- WS expected sequences -----------------------------------

# Each entry is (step, a_out, psum_out).
WS_GOLDEN = [
    (1, 0,    0),
    (2, 3,    15),
    (3, -2,   0),
    (4, 7,    135),
    (5, 0,    0),
    (6, 10,   170),
    (7, -1,  -47),
    (8, 127, -681),
    (9, -128, 1384),
]

WS_FAULTY_INPUT_C2 = [
    (1, 0,                                 0),
    (2, _signed_after_xor(3, MSB_OPERAND, 8), 15),  # a_out flipped, psum unchanged
    (3, -2,   0),
    (4, 7,    135),
    (5, 0,    0),
    (6, 10,   170),
    (7, -1,  -47),
    (8, 127, -681),
    (9, -128, 1384),
]

# w_reg = 5 (HELD). Storage-cell SEU (SEU-INJ-SPEC-2.1 R6/R15, Variant A): the
# flip is STORED, so w_reg = 5^128 = -123 from the strike at cycle 2 until the
# w_load at step 5 rewrites it from the independent source w_in = -3. Every MAC
# in between consumes the corrupted weight:
#   step 2: a_in(3)  * -123 + 0   = -369
#   step 3: a_in(-2) * -123 + 10  =  256
#   step 4: a_in(7)  * -123 + 100 = -761
#   step 5: w_load restores -> steps 5..9 golden.
_w_flipped = _signed_after_xor(5, MSB_OPERAND, 8)  # 5 ^ 128 → -123
WS_FAULTY_WEIGHT_C2 = [
    (1, 0,    0),
    (2, 3,    3 * _w_flipped + 0),                     # = -369
    (3, -2,  -2 * _w_flipped + 10),                    # =  256 (persists)
    (4, 7,    7 * _w_flipped + 100),                   # = -761 (persists)
    (5, 0,    0),                                      # w_load restores w_reg
    (6, 10,   170),
    (7, -1,  -47),
    (8, 127, -681),
    (9, -128, 1384),
]

WS_FAULTY_PSUM_C2 = [
    (1, 0,    0),
    (2, 3,    _signed_after_xor(15, MSB_ACC, 32)),    # = 15 ^ 0x80000000
    (3, -2,   0),                                      # overwritten by new MAC
    (4, 7,    135),
    (5, 0,    0),
    (6, 10,   170),
    (7, -1,  -47),
    (8, 127, -681),
    (9, -128, 1384),
]


# ---------------- IS expected sequences -----------------------------------

# (step, w_out, psum_out)
IS_GOLDEN = [
    (1, 0,    0),
    (2, 3,    15),
    (3, -2,   0),
    (4, 7,    135),
    (5, 0,    0),
    (6, 10,   170),
    (7, -1,  -47),
    (8, 127, -681),
    (9, -128, 1384),
]

# in_reg = 5 (HELD). Storage-cell SEU (R6/R16, Variant A): the flip is STORED,
# so in_reg = -123 from the strike at cycle 2 until the in_load at step 5. Every
# MAC in between consumes it — the dual of the WS-weight case above:
#   step 2: -123 * w_in(3)  + 0   = -369
#   step 3: -123 * w_in(-2) + 10  =  256
#   step 4: -123 * w_in(7)  + 100 = -761
_in_flipped = _signed_after_xor(5, MSB_OPERAND, 8)
IS_FAULTY_INPUT_C2 = [
    (1, 0,    0),
    (2, 3,    _in_flipped * 3 + 0),                    # = -369
    (3, -2,   _in_flipped * -2 + 10),                  # =  256 (persists)
    (4, 7,    _in_flipped * 7 + 100),                  # = -761 (persists)
    (5, 0,    0),                                      # in_load restores in_reg
    (6, 10,   170),
    (7, -1,  -47),
    (8, 127, -681),
    (9, -128, 1384),
]

IS_FAULTY_WEIGHT_C2 = [
    (1, 0,    0),
    (2, _signed_after_xor(3, MSB_OPERAND, 8), 15),    # w_out flipped, psum unchanged
    (3, -2,   0),
    (4, 7,    135),
    (5, 0,    0),
    (6, 10,   170),
    (7, -1,  -47),
    (8, 127, -681),
    (9, -128, 1384),
]

IS_FAULTY_PSUM_C2 = [
    (1, 0,    0),
    (2, 3,    _signed_after_xor(15, MSB_ACC, 32)),
    (3, -2,   0),
    (4, 7,    135),
    (5, 0,    0),
    (6, 10,   170),
    (7, -1,  -47),
    (8, 127, -681),
    (9, -128, 1384),
]


# ---------------- OS expected sequences -----------------------------------

# (step, a_out, b_out, psum_out)
OS_GOLDEN = [
    (1, 0,     0,    0),
    (2, 3,     2,    6),
    (3, 5,     4,    26),
    (4, -2,    3,    20),
    (5, 7,    -10,  -50),
    (6, 0,     0,    0),
    (7, 10,    10,   100),
    (8, 127,   127,  16229),
    (9, -128,  127, -27),
]

OS_FAULTY_INPUT_C2 = [
    (1, 0,     0,    0),
    (2, _signed_after_xor(3, MSB_OPERAND, 8), 2, 6),  # a_out flipped, psum unchanged
    (3, 5,     4,    26),
    (4, -2,    3,    20),
    (5, 7,    -10,  -50),
    (6, 0,     0,    0),
    (7, 10,    10,   100),
    (8, 127,   127,  16229),
    (9, -128,  127, -27),
]

OS_FAULTY_WEIGHT_C2 = [
    (1, 0,     0,    0),
    (2, 3,     _signed_after_xor(2, MSB_OPERAND, 8), 6),  # b_out flipped
    (3, 5,     4,    26),
    (4, -2,    3,    20),
    (5, 7,    -10,  -50),
    (6, 0,     0,    0),
    (7, 10,    10,   100),
    (8, 127,   127,  16229),
    (9, -128,  127, -27),
]

# OS PSUM corruption persists across compute cycles until the next clear.
# Subsequent MACs can push the value past INT32_MIN; wrap with _int32 to
# match the RTL's 32-bit two's-complement accumulator.
_psum_corrupt_step2 = _signed_after_xor(6, MSB_ACC, 32)
_p3 = _int32(5 * 4 + _psum_corrupt_step2)   # 26 - 2^31 (no wrap)
_p4 = _int32(-2 * 3 + _p3)                  # 20 - 2^31 (no wrap)
_p5 = _int32(7 * -10 + _p4)                 # -50 - 2^31 → wraps to +(2^31 - 50)
# step 6: clear=1 → psum_reg = 0 (fault gone).

OS_FAULTY_PSUM_C2 = [
    (1, 0,     0,    0),
    (2, 3,     2,    _psum_corrupt_step2),
    (3, 5,     4,    _p3),
    (4, -2,    3,    _p4),
    (5, 7,    -10,   _p5),
    (6, 0,     0,    0),
    (7, 10,    10,   100),
    (8, 127,   127,  16229),
    (9, -128,  127, -27),
]


# ---------------- pytest scaffolding --------------------------------------

@pytest.fixture(scope="module")
def ws_bin(tmp_path_factory):
    wd = tmp_path_factory.mktemp("ws_faulty")
    return compile_simulation(
        sources=[RTL_DIR / "pe" / "pe_mul_exact.v",
                 RTL_DIR / "pe" / "pe_ws_faulty.v", TB_DIR / "tb_pe_ws_faulty.v"],
        top_module="tb_pe_ws_faulty", work_dir=wd,
    ), wd


@pytest.fixture(scope="module")
def is_bin(tmp_path_factory):
    wd = tmp_path_factory.mktemp("is_faulty")
    return compile_simulation(
        sources=[RTL_DIR / "pe" / "pe_mul_exact.v",
                 RTL_DIR / "pe" / "pe_is_faulty.v", TB_DIR / "tb_pe_is_faulty.v"],
        top_module="tb_pe_is_faulty", work_dir=wd,
    ), wd


@pytest.fixture(scope="module")
def os_bin(tmp_path_factory):
    wd = tmp_path_factory.mktemp("os_faulty")
    return compile_simulation(
        sources=[RTL_DIR / "pe" / "pe_mul_exact.v",
                 RTL_DIR / "pe" / "pe_os_faulty.v", TB_DIR / "tb_pe_os_faulty.v"],
        top_module="tb_pe_os_faulty", work_dir=wd,
    ), wd


def _parse_ws_is(stdout: str, two_outputs: tuple[str, str]) -> list[tuple]:
    """Parse STEP lines with two output fields, e.g. ('a_out','psum_out') for WS."""
    a, b = two_outputs
    pat = re.compile(rf"STEP\s+(\d+)\s+{a}=(-?\d+)\s+{b}=(-?\d+)")
    return [(int(m[1]), int(m[2]), int(m[3])) for m in pat.finditer(stdout)]


def _parse_os(stdout: str) -> list[tuple]:
    pat = re.compile(r"STEP\s+(\d+)\s+a_out=(-?\d+)\s+b_out=(-?\d+)\s+psum_out=(-?\d+)")
    return [(int(m[1]), int(m[2]), int(m[3]), int(m[4])) for m in pat.finditer(stdout)]


def _run(sim_bin: Path, work_dir: Path, plusargs: list[str]) -> str:
    """Run vvp with custom plusargs by re-invoking via subprocess. We use the
    existing run_compiled helper extended via the optional `extra_argv`-like
    facility: pass plusargs through vcd_path=None and just call subprocess
    directly here for clarity."""
    # We open a fresh sub-dir per call to avoid stale output files.
    import subprocess, shutil
    vvp = shutil.which("vvp")
    proc = subprocess.run(
        [vvp, str(sim_bin), *plusargs],
        capture_output=True, text=True, cwd=work_dir, timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"vvp failed: {proc.stdout}\n{proc.stderr}")
    return proc.stdout


# ----- WS tests ------------------------------------------------------------

@pytest.mark.parametrize(
    "label,plusargs,expected",
    [
        ("golden",           ["+INJECT_EN=0"], WS_GOLDEN),
        ("inject_INPUT_c2",  ["+INJECT_EN=1", "+INJECT_CYCLE=2", "+INJECT_REG=0"], WS_FAULTY_INPUT_C2),
        ("inject_WEIGHT_c2", ["+INJECT_EN=1", "+INJECT_CYCLE=2", "+INJECT_REG=1"], WS_FAULTY_WEIGHT_C2),
        ("inject_PSUM_c2",   ["+INJECT_EN=1", "+INJECT_CYCLE=2", "+INJECT_REG=2"], WS_FAULTY_PSUM_C2),
    ],
)
def test_gate9_ws_faulty(ws_bin, label, plusargs, expected):
    sim_bin, wd = ws_bin
    stdout = _run(sim_bin, wd, plusargs)
    got = _parse_ws_is(stdout, ("a_out", "psum_out"))
    assert got == expected, (
        f"[WS / {label}] mismatch\n"
        f"  plusargs={plusargs}\n"
        f"  expected={expected}\n"
        f"  got     ={got}\n"
        f"  stdout:\n{stdout}"
    )


# ----- IS tests ------------------------------------------------------------

@pytest.mark.parametrize(
    "label,plusargs,expected",
    [
        ("golden",           ["+INJECT_EN=0"], IS_GOLDEN),
        ("inject_INPUT_c2",  ["+INJECT_EN=1", "+INJECT_CYCLE=2", "+INJECT_REG=0"], IS_FAULTY_INPUT_C2),
        ("inject_WEIGHT_c2", ["+INJECT_EN=1", "+INJECT_CYCLE=2", "+INJECT_REG=1"], IS_FAULTY_WEIGHT_C2),
        ("inject_PSUM_c2",   ["+INJECT_EN=1", "+INJECT_CYCLE=2", "+INJECT_REG=2"], IS_FAULTY_PSUM_C2),
    ],
)
def test_gate9_is_faulty(is_bin, label, plusargs, expected):
    sim_bin, wd = is_bin
    stdout = _run(sim_bin, wd, plusargs)
    got = _parse_ws_is(stdout, ("w_out", "psum_out"))
    assert got == expected, (
        f"[IS / {label}] mismatch\n"
        f"  plusargs={plusargs}\n"
        f"  expected={expected}\n"
        f"  got     ={got}\n"
        f"  stdout:\n{stdout}"
    )


# ----- OS tests ------------------------------------------------------------

@pytest.mark.parametrize(
    "label,plusargs,expected",
    [
        ("golden",           ["+INJECT_EN=0"], OS_GOLDEN),
        ("inject_INPUT_c2",  ["+INJECT_EN=1", "+INJECT_CYCLE=2", "+INJECT_REG=0"], OS_FAULTY_INPUT_C2),
        ("inject_WEIGHT_c2", ["+INJECT_EN=1", "+INJECT_CYCLE=2", "+INJECT_REG=1"], OS_FAULTY_WEIGHT_C2),
        ("inject_PSUM_c2",   ["+INJECT_EN=1", "+INJECT_CYCLE=2", "+INJECT_REG=2"], OS_FAULTY_PSUM_C2),
    ],
)
def test_gate9_os_faulty(os_bin, label, plusargs, expected):
    sim_bin, wd = os_bin
    stdout = _run(sim_bin, wd, plusargs)
    got = _parse_os(stdout)
    assert got == expected, (
        f"[OS / {label}] mismatch\n"
        f"  plusargs={plusargs}\n"
        f"  expected={expected}\n"
        f"  got     ={got}\n"
        f"  stdout:\n{stdout}"
    )


# ----- single-cycle SEU invariant (the #1 non-negotiable) ------------------
#
# A SEU must corrupt the injected register for EXACTLY ONE cycle, then the
# register returns to golden. At the single-PE output level this means: with one
# injection at compute cycle τ, the faulty output sequence differs from golden at
# EXACTLY step τ — for every (dataflow, register) — EXCEPT the OS partial_sum,
# which is a local accumulator: one MSB flip is baked once into the running sum
# and legitimately rides forward until the next `clear` (steps τ..last-compute).
# If any register held the flip beyond one cycle, the divergence would span more
# than {τ} and this test would fail (it caught exactly the WS-weight/IS-input
# persistence bug fixed 2026-06-21).

_INV_CYCLE = 3


def _diff_steps(golden: list[tuple], faulty: list[tuple]) -> set[int]:
    """Steps where the faulty output tuple differs from golden."""
    g = {row[0]: row[1:] for row in golden}
    f = {row[0]: row[1:] for row in faulty}
    return {s for s in g if g[s] != f.get(s)}


# Divergence windows under SEU-INJ-SPEC-2.1. "Single event" constrains the
# CAUSE, not the duration (R5): a STREAMING register is rewritten from an
# independent source every posedge, so its divergence is one step; a HELD
# register keeps the flip until its next load, which in this stimulus is the
# second w_load / in_load at step 5.
_RESTORE_STEP = 5               # the second w_load / in_load in this stimulus
_STREAMING_DIFF = {_INV_CYCLE}
_HELD_DIFF = set(range(_INV_CYCLE, _RESTORE_STEP))


@pytest.mark.parametrize(
    "reg,expected_diff",
    [
        (REG_INPUT,  _STREAMING_DIFF),   # a_reg streams right
        (REG_WEIGHT, _HELD_DIFF),        # w_reg is HELD for the tile
        (REG_PSUM,   _STREAMING_DIFF),   # psum_reg streams down
    ],
)
def test_gate9_ws_divergence_window(ws_bin, reg, expected_diff):
    sim_bin, wd = ws_bin
    golden = _parse_ws_is(_run(sim_bin, wd, ["+INJECT_EN=0"]), ("a_out", "psum_out"))
    faulty = _parse_ws_is(
        _run(sim_bin, wd, ["+INJECT_EN=1", f"+INJECT_CYCLE={_INV_CYCLE}", f"+INJECT_REG={reg}"]),
        ("a_out", "psum_out"),
    )
    diff = _diff_steps(golden, faulty)
    assert diff == expected_diff, (
        f"[WS reg={reg}] output diverges at steps {sorted(diff)}, expected "
        f"{sorted(expected_diff)}. A held register that diverges for one step "
        f"only is the SET idiom (R3/AP1); one that diverges past the load has a "
        f"masked restoring write (AP3)."
    )


@pytest.mark.parametrize(
    "reg,expected_diff",
    [
        (REG_INPUT,  _HELD_DIFF),        # in_reg is HELD for the tile
        (REG_WEIGHT, _STREAMING_DIFF),   # w_reg streams down
        (REG_PSUM,   _STREAMING_DIFF),   # psum_reg streams right
    ],
)
def test_gate9_is_divergence_window(is_bin, reg, expected_diff):
    sim_bin, wd = is_bin
    golden = _parse_ws_is(_run(sim_bin, wd, ["+INJECT_EN=0"]), ("w_out", "psum_out"))
    faulty = _parse_ws_is(
        _run(sim_bin, wd, ["+INJECT_EN=1", f"+INJECT_CYCLE={_INV_CYCLE}", f"+INJECT_REG={reg}"]),
        ("w_out", "psum_out"),
    )
    diff = _diff_steps(golden, faulty)
    assert diff == expected_diff, (
        f"[IS reg={reg}] output diverges at steps {sorted(diff)}, expected "
        f"{sorted(expected_diff)}. See the WS message for the two failure modes."
    )


@pytest.mark.parametrize(
    "reg,expected_diff",
    [
        (REG_INPUT,  {_INV_CYCLE}),
        (REG_WEIGHT, {_INV_CYCLE}),
        # OS psum is a local accumulator: the single flip propagates through the
        # running sum from the inject step until the next clear (step 6).
        (REG_PSUM,   {3, 4, 5}),
    ],
)
def test_gate9_os_single_cycle_invariant(os_bin, reg, expected_diff):
    sim_bin, wd = os_bin
    golden = _parse_os(_run(sim_bin, wd, ["+INJECT_EN=0"]))
    faulty = _parse_os(
        _run(sim_bin, wd, ["+INJECT_EN=1", f"+INJECT_CYCLE={_INV_CYCLE}", f"+INJECT_REG={reg}"])
    )
    diff = _diff_steps(golden, faulty)
    assert diff == expected_diff, (
        f"[OS reg={reg}] divergence steps {sorted(diff)}, expected {sorted(expected_diff)}. "
        f"For operand registers a SEU must be single-cycle; OS psum may propagate via accumulation."
    )
