#!/usr/bin/env python3
"""Rules of the layer redundancy schedule on an unchanged array, used by ``aceschedule.py``.

Every PE stays identical and the dataflow is fixed; the controller picks, per
layer, one rung:

  0  none.
  1  re-execute and compare outside the array: +cycles_l per inference (the
     layer runs twice; a mismatch triggers a third run). A single upset meets
     one execution, so the layer's FIT is removed.
  2  idle-row replication, only where the layer leaves enough rows idle to copy
     every row it uses: the stationary inputs of each used row are loaded into a
     spare row below the used block and the two drains are compared. The copy
     drains a cycle after the row it copies (its weights arrive through that
     row's w_reg), so every input load waits one cycle: +tiles_l cycles, the
     passes of the layer's T_map. An input or psum upset in a used row, and any upset in a copy row,
     corrupts one side only and is caught. Under IS the weight register of
     PE(r,c) only forwards the weight down column c (row r multiplies w_in, which
     comes from above; routing.py, pe_is_faulty.v), so its upset reaches the used
     rows below r and every copy row. The copy of row r then disagrees with row r
     unless the held inputs of the used rows up to r are zero in column c. The
     residual of the rung is therefore at most the FIT of the
     weight-register samples of the used rows, and exactly zero for a layer that
     uses one row: those samples hit no used row. OS forwards its weight the same
     way (b_reg). Under WS the weight is held and the psum runs down the columns,
     so the rung is not defined there.

Per layer the rules take the FIT (key ``fit_cert``) and its weight-register part
(``fit_cert_weight``), the live bit-cycles, the cycles of one inference and the
rows the layer uses. Every policy first takes rung 2 wherever it is available,
then upgrades layers to rung 1 in its own order, skipping a layer that rung 2
already removes whole:

  framework  FIT removed per added cycle, largest first
  occupancy  live bit-cycles of the layer, largest first
  last       the last layer first

and the curves give the removal against the added cycles (per cent of one
inference). An order can stall on a long layer, so ``select`` instead picks, for
every cycle budget of BUDGETS, the rung-1 layers within the budget: the subset
of largest estimated removal, the estimate being the FIT (framework) or the live
bit-cycles (occupancy); or a walk along the framework order (greedy) or from the
last layer backwards (last) that stops at the first layer over the budget,
monotone in the budget; or the same walks skipping such a layer (greedy_fill,
last_fill).
"""
from __future__ import annotations


BUDGETS = (0, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100)   # added cycles, per cent of one inference


def residual(table: list[dict], rung: dict, key: str = "fit_cert", key_w: str = "fit_cert_weight") -> float:
    """System FIT left by a schedule ``rung`` {layer: 0/1/2}."""
    left = 0.0
    for t in table:
        r = rung.get(t["layer"], 0)
        left += t[key] if r == 0 else (t[key_w] if r == 2 else 0.0)
    return left


def rung1_candidates(table: list[dict]) -> list[dict]:
    """Layers rung 1 can still improve: rung 2 already removes a one-row layer whole."""
    return [t for t in table if not (t["rung2_available"] and t["rung2_residual_exact"])]


def added_cycles(table: list[dict], rung: dict) -> int:
    """Rung 1 re-runs the layer; rung 2 delays every input load by a cycle while the copy drains."""
    return sum(t["cycles"] if rung.get(t["layer"], 0) == 1 else
               (t["rung2_cycles"] if rung.get(t["layer"], 0) == 2 else 0) for t in table)


def step_cost(t: dict) -> int:
    """Added cycles of moving layer ``t`` to rung 1 from where every policy starts."""
    return t["cycles"] - t["rung2_cycles"]


def curve(table: list[dict], order: list[int]) -> list[dict]:
    """Rung 2 wherever available, then rung 1 layer by layer in ``order``."""
    rung = {t["layer"]: 2 for t in table if t["rung2_available"]}
    cyc = sum(t["cycles"] for t in table)
    keep = {t["layer"] for t in rung1_candidates(table)}
    pts = [{"step": 0, "layer": None, "rung": "rung 2 where available", "schedule": dict(rung)}]
    for l in (l for l in order if l in keep):
        rung[l] = 1
        pts.append({"step": len(pts), "layer": l, "rung": 1, "schedule": dict(rung)})
    for p in pts:
        p["added_cycles"] = added_cycles(table, p["schedule"])
        p["added_cycles_pct"] = 100.0 * p["added_cycles"] / cyc
    return pts


def estimate(t: dict, policy: str) -> float:
    """What a policy believes rung 1 on layer ``t`` removes, beyond rung 2 where that is available."""
    if policy == "framework":
        return t["fit_cert_weight"] if t["rung2_available"] else t["fit_cert"]
    return t["bitcycle_share_weight"] if t["rung2_available"] else t["bitcycle_share"]


def select(table: list[dict], budget: float, policy: str) -> list[int]:
    """Rung-1 layers within ``budget`` added cycles.

    framework, occupancy: the subset of largest estimated removal (FIT, live bit-cycles).
    last, greedy: walk an order (from the output backwards; FIT per added cycle, largest
    first) and stop at the first layer that does not fit, so a larger budget keeps every layer of a
    smaller one. last_fill, greedy_fill: the same walk skipping a layer that does not fit; a skip can
    let a short layer in early and a longer, more useful one out later, so these are not monotone."""
    cand = rung1_candidates(table)
    base = policy.removesuffix("_fill")
    if base in ("last", "greedy"):
        keep = {t["layer"] for t in cand}
        order = ([t for t in sorted(cand, key=lambda t: -t["layer"])] if base == "last"
                 else [table[l] for l in framework_order(table) if l in keep])
        chosen, used = [], 0
        for t in order:
            if used + step_cost(t) <= budget:
                chosen.append(t["layer"])
                used += step_cost(t)
            elif base == policy:
                break
        return sorted(chosen)
    if len(cand) > 22:
        raise SystemExit(f"{len(cand)} candidate layers: too many for the exhaustive subset search")
    best, best_v, best_c = [], -1.0, 0
    for mask in range(1 << len(cand)):
        pick = [t for i, t in enumerate(cand) if mask >> i & 1]
        c = sum(step_cost(t) for t in pick)
        v = sum(estimate(t, policy) for t in pick)
        if c <= budget and (v > best_v * (1 + 1e-12) or (v >= best_v * (1 - 1e-12) and c < best_c)):
            best, best_v, best_c = [t["layer"] for t in pick], v, c
    return sorted(best)


def framework_order(table: list[dict]) -> list[int]:
    """Greedy rung-1 upgrades by the FIT they remove per added cycle."""
    def gain(t):
        left = t["fit_cert_weight"] if t["rung2_available"] else t["fit_cert"]
        return left / max(step_cost(t), 1)
    return [t["layer"] for t in sorted(table, key=lambda t: (-gain(t), t["layer"]))]
