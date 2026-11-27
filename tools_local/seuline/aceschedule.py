#!/usr/bin/env python3
"""Layer redundancy schedule of one map on its exact ACE FIT (``acefit.py`` output).

    python aceschedule.py --acefit <acefit_<m>_<df>_PE<n>.json> --out <dir>

The levels, their costs and the policies are those of ``schedule.py`` (the frozen
rules): level 2 wherever the layer leaves enough rows idle under IS / OS
(residual: the weight-register FIT of the layer), then level 1 by

  framework    the subset of largest FIT removal within the budget (exhaustive)
  greedy       FIT_l / C_l, largest first, stopping at the first layer over budget
  greedy_fill  the same walk skipping such a layer
  occupancy    the subset of largest ACE bit-cycles within the budget
  last         from the output layer backwards, stopping at the first over budget
  last_fill    the same walk skipping such a layer

on the per-layer FIT of the ACE population. The rows a
layer uses under IS / OS are its GEMM rows (output positions) on the array,
min(M, R); the occupancy rule counts ACE bit-cycles (register-cycles times width),
which the schedule gives in closed form, so it needs no fault evaluation. Every
removal carries a 95 % interval from the bootstrap draws of acefit (resampled within
each layer and register). Writes aceschedule_<map>.json and acebudget_<map>.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from schedule import BUDGETS, added_cycles, curve, framework_order, residual, select

WEIGHT = 1


def table_from_acefit(rep: dict, df: str) -> list[dict]:
    R = int(rep["pe"])
    bits = sum(t["ace_bitcycles"] for t in rep["layers"])
    out = []
    for t in rep["layers"]:
        u = min(int(t["gemm_M"]), R)
        rows = list(range(u))
        avail = df in ("IS", "OS") and u <= R - u
        w = t["registers"]["weight"]
        out.append({"layer": t["layer"], "cycles": int(t["cycles"]), "cycles_share": t["cycles"] / rep["n_run"],
                    "tiles": int(t["tiles"]), "bitcycle_share": t["ace_bitcycles"] / bits,
                    "bitcycle_share_weight": w["ace_bitcycles"] / bits,
                    "fit_share": t["fit_rel"] / rep["fit_rel_total"] if rep["fit_rel_total"] > 0 else None,
                    "rows_used": rows, "rows_idle": R - u, "rung2_available": avail,
                    "rung2_residual_exact": u == 1, "rung2_cycles": int(t["tiles"]) if avail else 0,
                    "fit_cert": t["fit_rel"], "fit_cert_weight": w["fit_rel"]})
    return out


def removal_ci(draws: np.ndarray, rung: dict) -> list[float]:
    """95 % interval of the removed fraction over the joint bootstrap draws (B, L, 3)."""
    system = draws.sum(axis=(1, 2))
    left = np.zeros(draws.shape[0])
    for l in range(draws.shape[1]):
        r = rung.get(l, 0)
        if r == 0:
            left += draws[:, l, :].sum(1)
        elif r == 2:
            left += draws[:, l, WEIGHT]
    rem = 1.0 - np.divide(left, system, out=np.zeros_like(left), where=system > 0)
    return [float(np.quantile(rem, 0.025)), float(np.quantile(rem, 0.975))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acefit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = Path(a.acefit)
    rep_in = json.loads(src.read_text())
    tag = rep_in["map"]
    df = tag.rsplit("_", 1)[1]
    draws = np.load(src.with_name(src.stem + "_boot.npz"))["draws"]
    table = table_from_acefit(rep_in, df)
    system = sum(t["fit_cert"] for t in table)
    if abs(system - rep_in["fit_rel_total"]) > 1e-9 * max(system, 1e-30):
        raise SystemExit(f"layer FIT sums to {system}, acefit total {rep_in['fit_rel_total']}")
    cyc = sum(t["cycles"] for t in table)
    if cyc != rep_in["n_run"]:
        raise SystemExit(f"layer cycles sum to {cyc}, acefit n_run {rep_in['n_run']}")

    def score(rung: dict) -> dict:
        left = residual(table, rung)
        return {"residual_fit_rel": left, "removal": 1.0 - left / system if system > 0 else None,
                "removal_ci95": removal_ci(draws, rung)}

    base = {t["layer"]: 2 for t in table if t["rung2_available"]}
    c2 = added_cycles(table, base)
    orders = {"framework": framework_order(table),
              "occupancy": [t["layer"] for t in sorted(table, key=lambda t: (-t["bitcycle_share"], t["layer"]))],
              "last": [t["layer"] for t in sorted(table, key=lambda t: -t["layer"])]}
    curves = {k: curve(table, o) for k, o in orders.items()}
    for pts in curves.values():
        for p in pts:
            p.update(score(p["schedule"]))
            p["schedule"] = {str(k): v for k, v in p["schedule"].items()}
    at_budget = {}
    for name in ("framework", "greedy", "greedy_fill", "occupancy", "last", "last_fill"):
        rows = []
        for B in BUDGETS:
            pick = select(table, B / 100.0 * cyc - c2, name)
            rung = {**base, **{l: 1 for l in pick}}
            ac = added_cycles(table, rung)
            rows.append({"budget_pct": B, "level1_layers": pick, "level2_layers": sorted(base),
                         "added_cycles": ac, "added_cycles_pct": 100.0 * ac / cyc,
                         "over_budget": ac > B / 100.0 * cyc, **score(rung)})
        at_budget[name] = rows
    rep = {"map": tag, "pe": rep_in["pe"], "population": "ACE register-cycles, exact single-bit outcomes",
           "fit_rel_total": system, "fit_rel_total_ci95": rep_in["fit_rel_total_ci95"], "n_run": cyc,
           "layers": table, "level2_only": {"layers": sorted(base), "added_cycles": c2,
                                            "added_cycles_pct": 100.0 * c2 / cyc, **score(base)},
           "orders": orders, "curves": curves, "at_budget": at_budget}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"aceschedule_{tag}_PE{rep_in['pe']}.json").write_text(json.dumps(rep, indent=1))
    with open(out / f"acebudget_{tag}_PE{rep_in['pe']}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["map", "pe", "policy", "budget_pct", "level1_layers", "level2_layers", "added_cycles_pct",
                    "over_budget", "removal", "removal_lo", "removal_hi"])
        for name, rows in at_budget.items():
            for r in rows:
                w.writerow([tag, rep_in["pe"], name, r["budget_pct"], " ".join(map(str, r["level1_layers"])),
                            " ".join(map(str, r["level2_layers"])), f"{r['added_cycles_pct']:.4f}",
                            int(r["over_budget"]), f"{r['removal']:.6f}", f"{r['removal_ci95'][0]:.6f}",
                            f"{r['removal_ci95'][1]:.6f}"])
    commit = os.environ.get("GIT_COMMIT") or subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                            text=True).stdout.strip()
    with open(out / "PROVENANCE.txt", "a") as fh:
        fh.write(f"{tag} PE{rep_in['pe']}: acefit={a.acefit} commit={commit}\n")
    print(json.dumps({"map": tag, "pe": rep_in["pe"], "level2_only": rep["level2_only"],
                      "framework_order": orders["framework"],
                      "at_budget": {k: [(r["budget_pct"], round(r["removal"], 4)) for r in v if r["budget_pct"]
                                        in (5, 10, 25)] for k, v in at_budget.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
