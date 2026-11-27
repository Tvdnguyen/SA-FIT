"""Algorithm 2 task enumeration.

A *task* is one fault trial: the Cartesian product
`(PE_r, PE_c) × {input, weight, partial_sum} × cycle ∈ T_map.active[PE_r, PE_c]`
for one layer. Each task maps 1:1 to one Parquet row.

The enumeration order is deterministic — sorted by (PE_r, PE_c, register,
global_cycle) — so the same shard slice on Speed always processes the
same tasks regardless of node, replay, or restart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

from ..fault_mapping.routing import Register
from ..profiling.tmap import TMap


# canonical names used in the Parquet library `register` column.
REGISTER_NAMES: dict[Register, str] = {
    Register.INPUT:  "input",
    Register.WEIGHT: "weight",
    Register.PSUM:   "partial_sum",
}

_REGISTERS_ORDERED: tuple[Register, ...] = (
    Register.INPUT,
    Register.WEIGHT,
    Register.PSUM,
)


@dataclass(frozen=True, slots=True)
class Task:
    """One Algorithm 2 fault trial."""
    pe_r: int
    pe_c: int
    register: Register
    global_cycle: int

    @property
    def register_name(self) -> str:
        return REGISTER_NAMES[self.register]


def enumerate_tasks(tmap: TMap) -> list[Task]:
    """Flatten a `TMap` into a sorted list of Tasks.

    Sort key: (pe_r, pe_c, register_enum_value, global_cycle). Determinism
    matters because shard slicing is `tasks[shard_id::total_shards]`.

    One task per (PE, register, active-cycle) — no synthetic augmentation, and
    no load-cycle augmentation (that hack is unnecessary under Variant A, and
    would now land on a posedge whose write is unmasked by R15/R16 → empty).

    Enumerating over ``T_map.active`` remains complete under the corrected
    persistence model, by the COLLAPSE RULE of SEU-INJ-SPEC-2.1 §II.2: a strike
    at an idle cycle inside a hold interval is stored and first consumed at the
    NEXT active cycle, so it produces exactly the same support as a strike at
    that active cycle. The set of distinct supports is therefore still indexed
    by the active cycles — but the probability WEIGHT is not, which is what
    :func:`residency_cycles_for_pe` supplies (D2 option (a), R20/R29).
    """
    out: list[Task] = []
    for (pe_r, pe_c), cycles in sorted(tmap.active.items()):
        for register in _REGISTERS_ORDERED:
            for c in cycles:  # cycles are already sorted by TMap.finalize()
                out.append(Task(pe_r=pe_r, pe_c=pe_c, register=register,
                                global_cycle=int(c)))

    # Canonical sort so shard slicing stays deterministic.
    out.sort(key=lambda t: (t.pe_r, t.pe_c, t.register.value, t.global_cycle))
    return out


# --------------------------------------------------------------------------- #
# Residency weights (SEU-INJ-SPEC-2.1 R29 / D2 option (a))                     #
# --------------------------------------------------------------------------- #
#
# A streaming register is rewritten from an independent upstream source every
# posedge, so a strike is exposed for exactly one cycle and only strikes at
# active cycles reach the output: weight 1 per entry.
#
# A HELD register is exposed for its whole hold interval. Every strike in the
# gap between two active cycles collapses onto the later one (§II.2), so the
# entry at t_k carries the gap it absorbs; the first entry of a pass absorbs the
# load-to-first-MAC gap. Strikes after the pass's last MAC produce EMPTY
# supports and are non-ACE, so they are NOT counted -- except for the OS
# accumulator, which still holds the value to be drained, so its last entry
# additionally absorbs the last-MAC-to-drain tail.

HELD_REGISTER: dict[str, Register] = {
    "WS": Register.WEIGHT,   # w_reg held for the tile
    "IS": Register.INPUT,    # in_reg held for the tile
    "OS": Register.PSUM,     # local accumulator, held until clear/drain
}


def residency_cycles_for_pe(
    active_cycles: Iterable[int],
    register: Register,
    dataflow: str,
    pass_map,
) -> dict[int, int]:
    """Per-entry exposure weight for one (PE, register): ``{cycle: weight}``.

    ``active_cycles`` are this PE's global golden-posedge active cycles (the
    T_map entries that :func:`enumerate_tasks` turned into rows).

    The closure invariant verified by V7 is that summing the returned weights
    reproduces the class's exposure numerator ``E^rho(PE)`` of R29 exactly.
    """
    if dataflow not in HELD_REGISTER:
        raise ValueError(f"unknown dataflow {dataflow!r}")
    cycles = sorted(int(c) for c in active_cycles)
    if register is not HELD_REGISTER[dataflow]:
        return {c: 1 for c in cycles}                      # streaming class

    # Group this PE's active cycles by pass, preserving order.
    by_pass: dict[int, list[int]] = {}
    for c in cycles:
        by_pass.setdefault(pass_map.resolve(c).pass_idx, []).append(c)

    is_accumulator = (dataflow == "OS")
    weights: dict[int, int] = {}
    for pass_idx, ts in by_pass.items():
        load_cycle, pass_end = pass_map.pass_bounds(pass_idx)
        prev = load_cycle
        for t in ts:
            # A T_map cycle can never precede its own pass's load; if it does,
            # the pass schedule and the T_map disagree and silently producing a
            # negative weight would corrupt every downstream FIT number.
            if t <= prev and t != ts[0]:
                raise ValueError(
                    f"non-increasing active cycles in pass {pass_idx}: "
                    f"{t} after {prev}"
                )
            w = t - prev
            if w < 1:
                raise ValueError(
                    f"cycle {t} is at or before its pass load {load_cycle} "
                    f"(pass {pass_idx}) — T_map and pass schedule disagree"
                )
            weights[t] = w
            prev = t
        if is_accumulator and ts:
            # The corrupted accumulator is still read out at drain.
            weights[ts[-1]] += max(0, pass_end - ts[-1])
    return weights


def slice_for_shard(
    tasks: list[Task],
    shard_id: int,
    total_shards: int,
) -> list[Task]:
    """Return this shard's deterministic slice using strided indexing.

    Strided (`tasks[shard_id::total_shards]`) is preferred over block
    slicing because adjacent global cycles for the same PE usually land
    in the same SA pass; striding spreads same-pass work across shards
    so a node failure doesn't stall a single pass entirely.
    """
    if not (0 <= shard_id < total_shards):
        raise ValueError(f"shard_id={shard_id} out of range [0, {total_shards})")
    return tasks[shard_id::total_shards]


def total_count(tasks: Iterable[Task]) -> int:
    """`len()` on a generator-or-list."""
    if hasattr(tasks, "__len__"):
        return len(tasks)
    return sum(1 for _ in tasks)


def iter_tasks(tasks: Iterable[Task]) -> Iterator[Task]:
    """Pass-through iterator; exists so callers can stream tasks without
    materializing the full list (useful when libraries grow into millions
    of entries on TrafficSignNet / ResNet)."""
    return iter(tasks)
