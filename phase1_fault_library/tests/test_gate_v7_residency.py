"""V7 — residency-weight correctness (SEU-INJ-SPEC-2.1 §VI.2, R29/R29.1).

Under the corrected fault model the task ENUMERATION is unchanged (a strike at
an idle cycle collapses onto the next active cycle, so no spatial pattern is
missed) but the probability WEIGHT is not: an entry at active cycle t_k stands
for the whole hold-interval gap it absorbs. Getting this wrong does not crash
anything — it silently biases every FIT number toward the streaming registers,
which is exactly the kind of defect that survives to publication.

The gate checks the three claims of the R29 table on synthetic schedules with
hand-computed answers:

  (a) streaming rows are all 1;
  (b) held rows reproduce the gaps, with the first entry of a pass absorbing the
      load-to-first-MAC gap and (OS psum only) the last entry absorbing the
      last-MAC-to-drain tail;
  (c) the closure invariant: the weights of a held register sum to the exposure
      numerator E^rho(PE), while a streaming register sums to N_active.
"""

from __future__ import annotations

import pytest

from phase1.algorithm2.pass_resolver import PassMap
from phase1.algorithm2.tasks import HELD_REGISTER, residency_cycles_for_pe
from phase1.fault_mapping.routing import Register


def _pass_map(dataflow: str, pass_cycle_counts: list[int]) -> PassMap:
    """A PassMap with the given per-pass cycle counts and a 1x1x1 pass grid per
    axis product — only the cycle schedule matters here."""
    return PassMap(
        dataflow=dataflow,
        pass_cycle_counts=pass_cycle_counts,
        n_m_chunks=len(pass_cycle_counts), n_k_tiles=1, n_n_tiles=1,
        m_chunk_size=4, k_chunk_size=4, n_chunk_size=4,
    )


# One pass of 20 golden posedges: posedge 1 = settle, 2 = load, 3.. = compute.
SINGLE_PASS = [20]
# Two passes of 20: pass 0 covers 1..20, pass 1 covers 21..40 (load at 22).
TWO_PASSES = [20, 20]


def test_v7a_streaming_rows_are_all_ones():
    pm = _pass_map("WS", SINGLE_PASS)
    for reg in (Register.INPUT, Register.PSUM):          # streaming under WS
        w = residency_cycles_for_pe([5, 6, 9, 14], reg, "WS", pm)
        assert w == {5: 1, 6: 1, 9: 1, 14: 1}, (
            f"WS {reg.name} is a streaming class and must weigh 1 per entry; "
            f"got {w}"
        )


def test_v7b_held_rows_absorb_the_gaps():
    """Load at posedge 2; actives 5, 6, 9, 14.

    first entry: 5 - 2 = 3   (load-to-first-MAC gap)
    then:        6 - 5 = 1,  9 - 6 = 3,  14 - 9 = 5
    Cycles after 14 are non-ACE for a held OPERAND (they reach no MAC) and are
    deliberately NOT counted.
    """
    pm = _pass_map("WS", SINGLE_PASS)
    w = residency_cycles_for_pe([5, 6, 9, 14], Register.WEIGHT, "WS", pm)
    assert w == {5: 3, 6: 1, 9: 3, 14: 5}, w
    assert sum(w.values()) == 14 - 2, "closure: sum must equal t_K - load"


def test_v7b_is_input_is_the_dual_held_class():
    pm = _pass_map("IS", SINGLE_PASS)
    held = residency_cycles_for_pe([5, 6, 9, 14], Register.INPUT, "IS", pm)
    streamed = residency_cycles_for_pe([5, 6, 9, 14], Register.WEIGHT, "IS", pm)
    assert held == {5: 3, 6: 1, 9: 3, 14: 5}
    assert set(streamed.values()) == {1}


def test_v7b_os_psum_absorbs_the_drain_tail():
    """OS psum is held AND accumulating: a strike after the last MAC still
    corrupts the value that is read out at drain, so the tail counts."""
    pm = _pass_map("OS", SINGLE_PASS)
    w = residency_cycles_for_pe([5, 6, 9, 14], Register.PSUM, "OS", pm)
    # same gaps, plus the 20 - 14 = 6 cycle tail on the last entry
    assert w == {5: 3, 6: 1, 9: 3, 14: 5 + 6}, w
    assert sum(w.values()) == 20 - 2, "closure: sum must equal drain - clear"


def test_v7c_gaps_restart_at_every_pass_load():
    """The first active cycle of each pass absorbs THAT pass's load gap, not the
    distance back into the previous pass — the register was legitimately
    rewritten in between."""
    pm = _pass_map("WS", TWO_PASSES)
    w = residency_cycles_for_pe([5, 9, 25, 30], Register.WEIGHT, "WS", pm)
    assert w == {5: 3, 9: 4, 25: 3, 30: 5}, w
    assert sum(w.values()) == (9 - 2) + (30 - 22)


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
def test_v7c_held_weight_dominates_streaming_weight(dataflow):
    """The whole point of R29: a held register's exposure is strictly larger
    than the active-MAC count whenever the schedule has idle gaps. If these came
    out equal, the FIT composition would keep the pre-fix bias."""
    pm = _pass_map(dataflow, SINGLE_PASS)
    actives = [5, 9, 14]
    held_reg = HELD_REGISTER[dataflow]
    streaming = next(r for r in (Register.INPUT, Register.WEIGHT, Register.PSUM)
                     if r is not held_reg)
    held_sum = sum(residency_cycles_for_pe(actives, held_reg, dataflow, pm).values())
    stream_sum = sum(
        residency_cycles_for_pe(actives, streaming, dataflow, pm).values())
    assert stream_sum == len(actives)
    assert held_sum > stream_sum, (
        f"{dataflow}: held exposure {held_sum} did not exceed the active-MAC "
        f"count {stream_sum} — the residency correction is a no-op."
    )


def test_v7d_rejects_a_cycle_before_its_pass_load():
    """A T_map cycle at or before its own pass's load means the schedule and the
    T_map disagree; a negative or zero weight must not be produced silently."""
    pm = _pass_map("WS", SINGLE_PASS)
    with pytest.raises(ValueError, match="pass load"):
        residency_cycles_for_pe([1], Register.WEIGHT, "WS", pm)


def test_v7d_rejects_unknown_dataflow():
    pm = _pass_map("WS", SINGLE_PASS)
    with pytest.raises(ValueError, match="unknown dataflow"):
        residency_cycles_for_pe([5], Register.WEIGHT, "RS", pm)
