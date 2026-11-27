"""V1/V2 — the SEU-versus-SET discrimination gates (SEU-INJ-SPEC-2.1 §VI.1).

Output-sequence divergence at the strike step is produced by BOTH fault models,
so it cannot decide which one the injector implements (R4). The single
observable that separates them is a **read-back of the stored register one cycle
after the strike, with no intervening legitimate write**:

    SEU  ->  stored value at tau+1 == golden ^ mask   (the cell holds the flip)
    SET  ->  stored value at tau+1 == golden          (only a wire was glitched)

This is exactly the check that would have caught the 2026-06-21 regression on
the day it landed, and it is why the faulty testbenches now print a `REGS` line
with hierarchical read-backs of every stored register.

  * **V1** covers all nine register classes: after a strike at tau, the injected
    register reads back flipped at tau+1 (held classes) or shows the flip at tau
    and restoration at tau+1 (streaming classes), and every *non-injected*
    register reads back golden throughout.
  * **V2** pins the persistence DURATION: the corruption must last exactly until
    the next independent write (the second `w_load` / `in_load` / `clear` in the
    stimulus), never less (AP2, a forced restore) and never more (AP3, a masked
    load).

The stimulus is the Gate-1 hand-picked sequence already driven by the faulty
testbenches: WS/IS load at steps 1 and 5, OS clear at steps 1 and 6.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from phase1.sa_runner import RTL_DIR, TB_DIR, compile_simulation

REG_INPUT, REG_WEIGHT, REG_PSUM = 0, 1, 2
MSB_OPERAND = 1 << 7
MSB_ACC = 1 << 31

STRIKE = 2          # inject cycle; a compute cycle with no load at tau->tau+1
RESTORE_WS_IS = 5   # the second w_load / in_load
RESTORE_OS = 6      # the second clear

# (dataflow, register-name-in-REGS-line, injected-register-code, is_held, mask)
CLASSES = [
    ("ws", "a_reg",    REG_INPUT,  False, MSB_OPERAND),
    ("ws", "w_reg",    REG_WEIGHT, True,  MSB_OPERAND),
    ("ws", "psum_reg", REG_PSUM,   False, MSB_ACC),
    ("is", "in_reg",   REG_INPUT,  True,  MSB_OPERAND),
    ("is", "w_reg",    REG_WEIGHT, False, MSB_OPERAND),
    ("is", "psum_reg", REG_PSUM,   False, MSB_ACC),
    ("os", "a_reg",    REG_INPUT,  False, MSB_OPERAND),
    ("os", "b_reg",    REG_WEIGHT, False, MSB_OPERAND),
    ("os", "psum_reg", REG_PSUM,   True,  MSB_ACC),
]

_RESTORE = {"ws": RESTORE_WS_IS, "is": RESTORE_WS_IS, "os": RESTORE_OS}


def _xor_signed(value: int, mask: int, bits: int) -> int:
    u = (value ^ mask) & ((1 << bits) - 1)
    return u - (1 << bits) if u >= (1 << (bits - 1)) else u


@pytest.fixture(scope="module")
def sims(tmp_path_factory) -> dict:
    """Compile the three faulty PE testbenches once."""
    out = {}
    for df in ("ws", "is", "os"):
        wd = tmp_path_factory.mktemp(f"v1v2_{df}")
        binary = compile_simulation(
            sources=[RTL_DIR / "pe" / f"pe_{df}_faulty.v",
                     TB_DIR / f"tb_pe_{df}_faulty.v"],
            top_module=f"tb_pe_{df}_faulty", work_dir=wd,
        )
        out[df] = (binary, wd)
    return out


def _run(sim_bin: Path, work_dir: Path, plusargs: list[str]) -> str:
    vvp = shutil.which("vvp")
    if vvp is None:
        pytest.skip("vvp (iverilog runtime) not on PATH")
    proc = subprocess.run([vvp, str(sim_bin), *plusargs],
                          capture_output=True, text=True, cwd=work_dir, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"vvp failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def _parse_regs(stdout: str) -> dict[int, dict[str, int]]:
    """`REGS <step> name=value ...` -> {step: {name: value}}."""
    out: dict[int, dict[str, int]] = {}
    for line in stdout.splitlines():
        m = re.match(r"REGS\s+(\d+)\s+(.*)$", line.strip())
        if not m:
            continue
        out[int(m.group(1))] = {
            k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", m.group(2))
        }
    if not out:
        raise AssertionError(
            "no REGS lines in the simulation output — the testbench is missing "
            "the V1/V2 stored-register read-back."
        )
    return out


def _readbacks(sims, df: str, reg_code: int | None) -> dict[int, dict[str, int]]:
    sim_bin, wd = sims[df]
    args = (["+INJECT_EN=0"] if reg_code is None else
            ["+INJECT_EN=1", f"+INJECT_CYCLE={STRIKE}", f"+INJECT_REG={reg_code}"])
    return _parse_regs(_run(sim_bin, wd, args))


# --------------------------------------------------------------------------- #
# V1 — read-back discrimination                                               #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("df,reg_name,reg_code,is_held,mask", CLASSES,
                         ids=[f"{d}-{n}" for d, n, *_ in CLASSES])
def test_v1_stored_state_is_corrupted(sims, df, reg_name, reg_code, is_held, mask):
    """The struck register's STORED value carries the flip (R4)."""
    golden = _readbacks(sims, df, None)
    faulty = _readbacks(sims, df, reg_code)
    bits = 32 if mask == MSB_ACC else 8

    at_strike = faulty[STRIKE][reg_name]
    if (df, reg_name) == ("os", "psum_reg"):
        # OS accumulates: the stored value is golden + err, not golden ^ mask
        # (R6 generalized form), so only assert that an upset landed.
        assert at_strike != golden[STRIKE][reg_name], (
            "OS psum_reg unchanged at the strike step — no upset was applied."
        )
    else:
        expected = _xor_signed(golden[STRIKE][reg_name], mask, bits)
        assert at_strike == expected, (
            f"[{df}.{reg_name}] stored value at the strike step is {at_strike}, "
            f"expected golden({golden[STRIKE][reg_name]}) ^ mask = {expected}. "
            "The injector did not corrupt the stored state."
        )

    nxt = faulty[STRIKE + 1][reg_name]
    if is_held:
        assert nxt != golden[STRIKE + 1][reg_name], (
            f"[{df}.{reg_name}] HELD register reads back GOLDEN at step "
            f"{STRIKE + 1} with no intervening load. That is a Single Event "
            "TRANSIENT on the read path (R3/AP1), not a storage-cell SEU. "
            "This is the exact 2026-06-21 regression."
        )
    else:
        assert nxt == golden[STRIKE + 1][reg_name], (
            f"[{df}.{reg_name}] STREAMING register still differs from golden at "
            f"step {STRIKE + 1}; it must be overwritten from its independent "
            "source every posedge (R6)."
        )


@pytest.mark.parametrize("df,reg_name,reg_code,is_held,mask", CLASSES,
                         ids=[f"{d}-{n}" for d, n, *_ in CLASSES])
def test_v1_non_injected_registers_stay_golden(sims, df, reg_name, reg_code,
                                               is_held, mask):
    """AP6: exactly one register is disturbed by one event."""
    golden = _readbacks(sims, df, None)
    faulty = _readbacks(sims, df, reg_code)
    for step in sorted(golden):
        for name, g in golden[step].items():
            if name == reg_name:
                continue
            if step >= STRIKE and name.startswith("psum"):
                # psum legitimately carries the corrupted operand's MAC result.
                continue
            assert faulty[step][name] == g, (
                f"[{df}, injected {reg_name}] non-injected {name} differs at "
                f"step {step}: {faulty[step][name]} != golden {g}. One event "
                "must disturb exactly one register (AP6)."
            )


# --------------------------------------------------------------------------- #
# V2 — persistence duration                                                    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "df,reg_name,reg_code,mask",
    [(d, n, c, m) for d, n, c, held, m in CLASSES if held],
    ids=[f"{d}-{n}" for d, n, _c, held, _m in CLASSES if held],
)
def test_v2_persists_until_the_next_independent_write(sims, df, reg_name,
                                                      reg_code, mask):
    """Corrupted on every step in [tau, t_L-1]; golden from t_L onward (R6)."""
    golden = _readbacks(sims, df, None)
    faulty = _readbacks(sims, df, reg_code)
    t_restore = _RESTORE[df]

    for step in range(STRIKE, t_restore):
        assert faulty[step][reg_name] != golden[step][reg_name], (
            f"[{df}.{reg_name}] corruption already gone at step {step} "
            f"(restoring write is at {t_restore}). Something ends the upset "
            "early — a forced restore or a shadow copy (AP2)."
        )
    for step in range(t_restore, max(golden) + 1):
        assert faulty[step][reg_name] == golden[step][reg_name], (
            f"[{df}.{reg_name}] still corrupted at step {step}, at or after the "
            f"restoring write at {t_restore}. The load/clear branch must not be "
            "masked (AP3, R15/R16)."
        )


@pytest.mark.parametrize("df,reg_name,reg_code",
                         [("ws", "w_reg", REG_WEIGHT), ("is", "in_reg", REG_INPUT)])
def test_v2_error_term_is_constant_across_the_hold(sims, df, reg_name, reg_code):
    """A held operand keeps the SAME +/-2^b delta for the whole hold interval —
    this is what makes the mask bit-independent (R31 / lem:bitindep)."""
    golden = _readbacks(sims, df, None)
    faulty = _readbacks(sims, df, reg_code)
    deltas = {faulty[s][reg_name] - golden[s][reg_name]
              for s in range(STRIKE, _RESTORE[df])}
    assert len(deltas) == 1, (
        f"[{df}.{reg_name}] the stored error term varies across the hold: "
        f"{sorted(deltas)}. A single stored flip must give one constant delta."
    )


# --------------------------------------------------------------------------- #
# V5 — golden equivalence with injection disabled (AP5)                        #
# --------------------------------------------------------------------------- #
#
# The comparison has to pit a configuration that WOULD fire against one that
# would not. An earlier version of this gate compared `+INJECT_EN=0` against
# `+INJECT_EN=1 +INJECT_CYCLE=999`: both are no-ops whether or not the enable is
# honoured, so mutation M4 (drop `inject_enable` from the guard) sailed straight
# through it. V6 caught that hole; the fix is to keep the cycle REACHABLE and
# vary only the enable.


@pytest.mark.parametrize("df", ["ws", "is", "os"])
@pytest.mark.parametrize("reg", [REG_INPUT, REG_WEIGHT, REG_PSUM])
def test_v5_injection_disabled_is_bit_identical(sims, df, reg):
    """At inject_enable = 0 the faulty PE must be bit-identical to golden — in
    the stored state as well as the outputs — even when the cycle, PE and
    register select a strike that WOULD land (AP5)."""
    disabled_but_targeted = _run(
        *sims[df],
        ["+INJECT_EN=0", f"+INJECT_CYCLE={STRIKE}", f"+INJECT_REG={reg}",
         "+INJECT_PE_R=0", "+INJECT_PE_C=0"],
    )
    never_fires = _run(
        *sims[df],
        ["+INJECT_EN=0", "+INJECT_CYCLE=999", f"+INJECT_REG={reg}"],
    )
    assert _parse_regs(disabled_but_targeted) == _parse_regs(never_fires), (
        f"[{df} reg={reg}] the PE behaved differently with a REACHABLE strike "
        "cycle even though inject_enable was 0 — the enable is not part of the "
        "guard, so a production golden run would silently be corrupted (AP5)."
    )


@pytest.mark.parametrize("df", ["ws", "is", "os"])
def test_v5_enable_actually_gates(sims, df):
    """The dual of the above: with the SAME reachable cycle, flipping the enable
    on MUST change something. A gate that only checks 'disabled == golden' would
    also pass on an injector that never fires at all."""
    off = _parse_regs(_run(
        *sims[df], ["+INJECT_EN=0", f"+INJECT_CYCLE={STRIKE}", "+INJECT_REG=1"]))
    on = _parse_regs(_run(
        *sims[df], ["+INJECT_EN=1", f"+INJECT_CYCLE={STRIKE}", "+INJECT_REG=1"]))
    assert off != on, (
        f"[{df}] enabling injection at a reachable cycle changed nothing — the "
        "injector is inert and every 'no fault found' result would be vacuous."
    )
