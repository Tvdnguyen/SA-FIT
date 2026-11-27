"""Framework FIT over the fault space that the RTL Monte Carlo injector reaches.

The Monte Carlo injector flips every flip-flop bit of the array (input 8, weight 8 and accumulator W bits
per PE) at every clock edge of every pass, except in the load interval of the held register: the edge that
loads the stationary operand (WS weight, IS input) or clears the OS accumulator ignores the injection.
Stage 3 (acefit) evaluates that interval as a stratum of its own (acegate8 blocks). This script recomputes,
from the same W-bit Stage-2 samples (accwidth.py), the failing bit-cycles F of one inference over the
compute-edge strata only (acepop8 blocks), in total, per layer, per register and per PE, and the part of F
that each protection of the paper removes.

Estimator of acefit.py and pe_fit.py (SEULine commit b2f5dc8d28), unchanged. A stratum s is one register g
of the compute edges of layer l, or the load interval of layer l. It holds N_s register-cycles
(n_ace_per_register[g], n_gate), n_s of them drawn, and kappa_i, the popcount of fail_exact, is the number
of failing bits of sample i (W-bit verdicts for the accumulator, 8-bit for an operand):

    F_s  = N_s / n_s * sum_{i in s} kappa_i
    F_lp = sum_{s in l} N_s / n_s * sum_{i in s, PE(i) = p} kappa_i,      p = r * C + c
    F    = sum_s F_s,        FIT10 = FIT_bit * f / f_clk * F,    f = 10 per s, f_clk = 100 MHz.

A protection removes the samples that satisfy a predicate x_i: the layer redundancy schedule every sample
of a level-1 layer and every non-weight sample of a level-2 layer (level 1 wins for a layer listed at both
levels), register TMR every sample of a PE of the critical set K. Removed F = sum_s N_s mean(kappa_i x_i),
residual F = F - removed F. The protected sets are those of the paper, selected with the load stratum:
policy "framework" at the budgets of 10 and 25 % (acebudget CSV) and the K = 5 critical PEs of the per-PE
split (pefit JSON). Their reselection without the load stratum is reported beside them and used for
nothing else.

Uncertainty: every F (total, layer, PE, removed and residual of each protection) carries a bootstrap
standard error (*_boot_se) and a 95 % percentile interval (*_ci95), from --boot replicates with a fixed
--seed that resample the drawn samples with replacement within each stratum (layer and register), each
sample with its image and verdicts, as the bootstrap of the paper does; one set of replicates serves every
quantity of a map. A sample without a failing bit adds nothing to these sums, so a replicate only needs
the resample counts of the m failing samples of a stratum, which are multinomial(n_s; 1/n_s, ..., 1/n_s,
1 - m/n_s) without the last class: the law of the full count vector restricted to them. F_total_se and
F_removed_se are the normal-approximation standard errors sqrt(sum_s N_s^2 var(kappa_i x_i) / n_s).

Self-check: with the load stratum, the total, layer and PE values must equal the acefit and pe_fit
outputs, the schedules and the critical set must be reselected identically, and the FIT, cycles and
removals must reproduce tab_tradeoff.tex to its rounding (tab_board.tex for two values without the
stratum). Every check is printed, and the exit code is 1 if one fails. The script only reads its inputs
and writes under --out: fw_space_<net>_<DF>.json per network, fw_space.json (all networks, without the
load stratum, in the form ``mc_agg.py --fw`` reads: total_F, and removed_F / residual_F under sched10,
sched25 and tmr5, each *_se being the bootstrap standard error), fw_space_summary.csv (all columns without
the load stratum unless named with_load) and fw_space_checks.csv.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import zlib
from pathlib import Path

import numpy as np

NAMES = ("input", "weight", "partial_sum")
WEIGHT = 1
HELD = {"WS": 1, "IS": 0, "OS": 2}
ACC_WIDTH = {"WS": 19, "IS": 19, "OS": 22}
SELECTED = ("lenet5:WS", "cifar_colt:IS", "resnet8:IS", "alexnet:WS", "vgg16:IS", "traffic_sign_net:IS",
            "kws_cnn:WS")
BUDGETS = (10, 25)
RTOL = 1e-9

# tab_tradeoff.tex: FIT at 10 inferences per second (1e-6) and added cycles (%) as printed; per budget
# (cycles, FIT, removed fraction), the fractions as listed in its comment block; TMR (FIT, top-5 share);
# the critical sets of compare_8_16_32.csv.
PAPER = {
    ("lenet5", "WS"): {"fit": "0.0618", "sched": {10: ("2.2", "0.0462", "0.252608"), 25: ("19.8", "0.0202", "0.672276")},
                       "tmr": ("0.0497", "0.1947"), "crit": ((3, 0), (7, 5), (2, 5), (1, 0), (1, 1))},
    ("cifar_colt", "IS"): {"fit": "27.9", "sched": {10: ("5.4", "4.53", "0.837530"), 25: ("20.7", "1.88", "0.932603")},
                           "tmr": ("12.4", "0.5568"), "crit": ((0, 1), (0, 2), (0, 0), (0, 4), (0, 7))},
    ("resnet8", "IS"): {"fit": "8.49", "sched": {10: ("8.9", "7.45", "0.122233"), 25: ("22.6", "6.05", "0.287804")},
                        "tmr": ("7.40", "0.1286"), "crit": ((0, 7), (1, 0), (2, 5), (3, 4), (6, 1))},
    ("alexnet", "WS"): {"fit": "44.7", "sched": {10: ("3.6", "43.4", "0.028931"), 25: ("21.6", "18.9", "0.577225")},
                        "tmr": ("39.6", "0.1141"), "crit": ((2, 6), (0, 2), (3, 2), (0, 7), (0, 3))},
    ("vgg16", "IS"): {"fit": "33.3", "sched": {10: ("6.3", "29.8", "0.104531"), 25: ("22.6", "19.5", "0.414636")},
                      "tmr": ("26.9", "0.1937"), "crit": ((3, 4), (5, 4), (5, 2), (1, 7), (5, 0))},
    ("traffic_sign_net", "IS"): {"fit": "2.39",
                                 "sched": {10: ("0.3", "1.81", "0.243027"), 25: ("18.8", "1.66", "0.306992")},
                                 "tmr": ("1.89", "0.2085"), "crit": ((0, 0), (0, 3), (0, 7), (0, 2), (0, 4))},
    ("kws_cnn", "WS"): {"fit": "5.51", "sched": {10: ("1.8", "5.46", "0.008841"), 25: ("14.9", "4.88", "0.114127")},
                        "tmr": ("4.81", "0.1270"), "crit": ((4, 1), (3, 2), (4, 4), (2, 2), (1, 4))},
}
# tab_board.tex, column Framework: FIT of the array at full utilization (1e-4) without the load stratum.
BOARD = {("lenet5", "WS"): "0.36", ("traffic_sign_net", "IS"): "2.70"}


class Stratum:
    """The drawn samples of one register of the compute edges of a layer, or of its load interval."""

    __slots__ = ("layer", "reg", "load", "N", "k", "pe")

    def __init__(self, layer: int, reg: int, load: bool, N: int, k: np.ndarray, pe: np.ndarray):
        self.layer, self.reg, self.load, self.N, self.k, self.pe = layer, reg, load, N, k, pe

    @property
    def n(self) -> int:
        return int(self.k.size)


class Checks:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, mp: str, what: str, mine, ref, ok) -> None:
        def fmt(x):
            return f"{x:.9g}" if isinstance(x, float) else str(x)

        ok = bool(ok)
        self.rows.append({"map": mp, "check": what, "mine": fmt(mine), "ref": fmt(ref), "ok": ok})
        print(f"  {'ok  ' if ok else 'FAIL'}  {what}: {fmt(mine)} vs {fmt(ref)}", flush=True)

    def close(self, mp: str, what: str, mine: float, ref: float, rtol: float = RTOL, atol: float = 0.0) -> None:
        mine, ref = float(mine), float(ref)
        self.add(mp, what, mine, ref, abs(mine - ref) <= atol + rtol * abs(ref))

    def allclose(self, mp: str, what: str, mine, ref, rtol: float = RTOL) -> None:
        mine = np.asarray(mine, np.float64).ravel()
        ref = np.asarray(ref, np.float64).ravel()
        ok = mine.shape == ref.shape and ref.size > 0
        dev = float(np.abs(mine - ref).max()) if ok else float("nan")
        if ok:
            ok = bool(np.all(np.abs(mine - ref) <= rtol * (np.abs(ref) + np.abs(ref).max())))
        self.add(mp, what, f"max |difference| {dev:.3g}", f"{ref.size} values", ok)

    def rounds(self, mp: str, what: str, mine: float, printed: str) -> None:
        dec = len(printed.split(".")[1]) if "." in printed else 0
        mine = float(mine)
        self.add(mp, what, mine, printed, abs(mine - float(printed)) <= 0.5 * 10.0 ** (-dec) * (1 + 1e-9))


def popcount(x) -> np.ndarray:
    x = np.asarray(x, np.uint64)
    c = np.zeros(x.shape, np.int64)
    for b in range(32):
        c += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    return c


def load_blocks(roots: list[str], mp: str, sub: str, l: int, keys: tuple, consts: tuple):
    """Blocks of layer ``l`` under every root, in the order acefit reads them: ``keys`` concatenated,
    ``consts`` equal in every block. None if there is no block."""
    cat: dict[str, list] = {k: [] for k in keys}
    ref, nfiles = None, 0
    for root in roots:
        files = sorted(glob.glob(f"{root}/{mp}/{sub}/L{l:02d}_b*.npz"))
        ids = []
        for f in files:
            with np.load(f) as z:
                miss = [k for k in ("sample",) + tuple(keys) + tuple(consts) if k not in z.files]
                if miss:
                    raise SystemExit(f"{f}: no {', '.join(miss)}")
                c = {k: np.asarray(z[k]).tolist() for k in consts}
                if ref is None:
                    ref = c
                elif c != ref:
                    raise SystemExit(f"{f}: {c} differs from the first block of the layer, {ref}")
                for k in keys:
                    cat[k].append(np.asarray(z[k]))
                ids.append(np.asarray(z["sample"]))
        if ids:
            s = np.concatenate(ids)
            if np.unique(s).size != s.size:
                raise SystemExit(f"{root}/{mp}/{sub} L{l:02d}: a sample appears in two blocks")
        nfiles += len(files)
    if not nfiles:
        return None
    return {k: np.concatenate(v) for k, v in cat.items()}, ref, nfiles


def load_strata(rep: dict, df: str, W: int) -> tuple[list[Stratum], dict]:
    """The compute-edge strata (acepop8) and the load-interval strata (acegate8) of every layer."""
    R, mp, roots = int(rep["pe"]), rep["map"], list(rep["roots"])
    missing = [r for r in roots if not Path(r).is_dir()]
    if missing:
        raise SystemExit(f"{mp}: roots of the acefit run not found: {missing}")
    arr = {"acc_width": W, "pe_rows": R, "pe_cols": R}
    strata: list[Stratum] = []
    nfiles = {"acepop8": 0, "acegate8": 0}
    for lay in rep["layers"]:
        l = int(lay["layer"])
        got = load_blocks(roots, mp, "acepop8", l, ("reg", "r", "c", "fail_exact"),
                          ("n_ace_per_register",) + tuple(arr))
        if got is None:
            raise SystemExit(f"{mp} L{l:02d}: no acepop8 block under {roots}")
        cat, ref, nf = got
        nfiles["acepop8"] += nf
        if any(int(ref[k]) != v for k, v in arr.items()):
            raise SystemExit(f"{mp} L{l:02d}: acepop8 blocks of {ref}, expected {arr}")
        n_ace = np.asarray(ref["n_ace_per_register"], np.int64)
        fe, reg = cat["fail_exact"].astype(np.int64), cat["reg"].astype(np.int64)
        r, c = cat["r"].astype(np.int64), cat["c"].astype(np.int64)
        if (fe >> np.where(reg == 2, W, 8)).any():
            raise SystemExit(f"{mp} L{l:02d}: a failing bit above the width of its register")
        if r.min() < 0 or c.min() < 0 or r.max() >= R or c.max() >= R:
            raise SystemExit(f"{mp} L{l:02d}: a sample outside the {R}x{R} array")
        if fe.size != int(lay["samples"]):
            raise SystemExit(f"{mp} L{l:02d}: {fe.size} samples, acefit {lay['samples']}")
        k, pe = popcount(fe), r * R + c
        for g, nm in enumerate(NAMES):
            m = reg == g
            js = lay["registers"][nm]
            if int(js["n_ace"]) != int(n_ace[g]) or int(js["samples"]) != int(m.sum()):
                raise SystemExit(f"{mp} L{l:02d} {nm}: N = {n_ace[g]}, n = {m.sum()}; "
                                 f"acefit {js['n_ace']}, {js['samples']}")
            if n_ace[g] > 0 and not m.any():
                raise SystemExit(f"{mp} L{l:02d}: {n_ace[g]} {nm} register-cycles and no sample")
            if m.any():
                strata.append(Stratum(l, g, False, int(n_ace[g]), k[m], pe[m]))
        got = load_blocks(roots, mp, "acegate8", l, ("r", "c", "fail_exact"),
                          ("n_gate", "held_register") + tuple(arr))
        if got is None:
            raise SystemExit(f"{mp} L{l:02d}: no acegate8 block (load-interval stratum) under {roots}")
        gcat, gref, nf = got
        nfiles["acegate8"] += nf
        held, n_gate = int(gref["held_register"]), int(gref["n_gate"])
        if any(int(gref[k]) != v for k, v in arr.items()) or held != HELD[df]:
            raise SystemExit(f"{mp} L{l:02d}: acegate8 blocks of {gref}, expected {arr}, held register {HELD[df]}")
        fg = gcat["fail_exact"].astype(np.int64)
        gr, gc = gcat["r"].astype(np.int64), gcat["c"].astype(np.int64)
        if (fg >> (W if held == 2 else 8)).any():
            raise SystemExit(f"{mp} L{l:02d}: a failing load-interval bit above the width of the register")
        if gr.min() < 0 or gc.min() < 0 or gr.max() >= R or gc.max() >= R:
            raise SystemExit(f"{mp} L{l:02d}: a load-interval sample outside the {R}x{R} array")
        js = lay["registers"][NAMES[held]]
        if n_gate != int(lay["n_gate"]) or fg.size != int(js.get("gate_samples", -1)):
            raise SystemExit(f"{mp} L{l:02d}: load interval N = {n_gate}, n = {fg.size}; "
                             f"acefit {lay['n_gate']}, {js.get('gate_samples')}")
        strata.append(Stratum(l, held, True, n_gate, popcount(fg), gr * R + gc))
    return strata, nfiles


def estimate(strata: list[Stratum], pred=None) -> tuple[float, float]:
    """sum_s N_s mean(kappa x) over ``strata`` and its standard error; x = 1, or ``pred(stratum)``."""
    f = v = 0.0
    for s in strata:
        x = s.k.astype(np.float64)
        if pred is not None:
            x = x * pred(s)
        f += s.N * float(x.mean())
        if s.n > 1:
            v += float(s.N) ** 2 * float(x.var(ddof=1)) / s.n
    return f, math.sqrt(v)


def per_pe(strata: list[Stratum], P: int) -> np.ndarray:
    out = np.zeros(P)
    for s in strata:
        out += s.N / s.n * np.bincount(s.pe, weights=s.k.astype(np.float64), minlength=P)
    return out


def bootstrap(strata: list[Stratum], L: int, P: int, preds: dict, B: int, rng) -> dict:
    """B replicates of the total, layer, PE and removed sums, resampling within every stratum."""
    tot, lay, pe = np.zeros(B), np.zeros((B, L)), np.zeros((B, P))
    rem = {name: np.zeros(B) for name in preds}
    for s in strata:
        f = np.flatnonzero(s.k > 0)
        if f.size == 0:
            continue
        p = np.full(f.size + 1, 1.0 / s.n)
        p[-1] = max(0.0, 1.0 - f.size / s.n)
        cnt = rng.multinomial(s.n, p, size=B)[:, :f.size].astype(np.float64)
        w, kf = s.N / s.n, s.k[f].astype(np.float64)
        t = w * (cnt @ kf)
        tot += t
        lay[:, s.layer] += t
        Y = np.zeros((f.size, P))
        Y[np.arange(f.size), s.pe[f]] = kf
        pe += w * (cnt @ Y)
        for name, pred in preds.items():
            x = np.broadcast_to(np.asarray(pred(s), np.float64), (s.n,))[f]
            rem[name] += w * (cnt @ (kf * x))
    return {"total": tot, "layer": lay, "pe": pe, "removed": rem}


def boot_stats(x: np.ndarray):
    """Standard error and 95 % percentile interval of bootstrap replicates (first axis)."""
    se = x.std(axis=0, ddof=1)
    lo, hi = np.quantile(x, 0.025, axis=0), np.quantile(x, 0.975, axis=0)
    if x.ndim == 1:
        return float(se), [float(lo), float(hi)]
    return [float(v) for v in se], [[float(a), float(b)] for a, b in zip(lo, hi)]


def schedule_pred(levels: dict):
    def pred(s: Stratum):
        lv = levels.get(s.layer, 0)
        return lv == 1 or (lv == 2 and s.reg != WEIGHT)
    return pred


def tmr_pred(crit_idx: list[int]):
    cset = np.asarray(crit_idx, np.int64)

    def pred(s: Stratum):
        return np.isin(s.pe, cset)
    return pred


def variant(strata: list[Stratum], L: int, P: int, preds: dict, fit10, fit_sa, B: int, rng) -> dict:
    """F of one set of strata, total, per layer, register and PE, and what each protection removes."""
    F, se = estimate(strata)
    bt = bootstrap(strata, L, P, preds, B, rng)
    lreg = [[estimate([s for s in strata if s.layer == l and s.reg == g])[0] for g in range(3)] for l in range(L)]
    F_load = estimate([s for s in strata if s.load])[0]
    out = {"F_total": F, "F_total_se": se}
    out["F_total_boot_se"], out["F_total_ci95"] = boot_stats(bt["total"])
    out.update({"FIT10": fit10(F), "FIT10_e-6": fit10(F) * 1e6,
                "FIT10_ci95_e-6": [fit10(x) * 1e6 for x in out["F_total_ci95"]],
                "FIT_SA_e-4": fit_sa(F) * 1e4, "F_load": F_load, "load_share": F_load / F if F > 0 else 0.0,
                "F_register": {nm: float(sum(lreg[l][g] for l in range(L))) for g, nm in enumerate(NAMES)},
                "F_layer": [estimate([s for s in strata if s.layer == l])[0] for l in range(L)]})
    out["F_layer_boot_se"], out["F_layer_ci95"] = boot_stats(bt["layer"])
    out["F_layer_register"] = lreg
    out["F_pe"] = per_pe(strata, P).tolist()
    out["F_pe_boot_se"], out["F_pe_ci95"] = boot_stats(bt["pe"])
    out["F_layer_pe"] = [per_pe([s for s in strata if s.layer == l], P).tolist() for l in range(L)]

    def removed(name: str) -> dict:
        rm, rse = estimate(strata, preds[name])
        rb = bt["removed"][name]
        d = {"F_removed": rm, "F_removed_se": rse}
        d["F_removed_boot_se"], d["F_removed_ci95"] = boot_stats(rb)
        d["removed_fraction"] = rm / F if F > 0 else 0.0
        d["removed_fraction_ci95"] = boot_stats(np.divide(rb, bt["total"], out=np.zeros(B),
                                                          where=bt["total"] > 0))[1]
        d["F_residual"] = F - rm
        d["F_residual_boot_se"], d["F_residual_ci95"] = boot_stats(bt["total"] - rb)
        d["FIT10_residual"] = fit10(F - rm)
        d["FIT10_residual_e-6"] = fit10(F - rm) * 1e6
        d["FIT10_residual_ci95_e-6"] = [fit10(x) * 1e6 for x in d["F_residual_ci95"]]
        return d

    out["schedule"] = {name: removed(name) for name in preds if name != "tmr"}
    out["tmr"] = removed("tmr")
    return out


def paper_sets(path: Path, mp: str) -> dict:
    """Schedules of policy "framework" at the budgets of the paper (aceschedule acebudget CSV)."""
    with path.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["policy"] == "framework"]
    out = {}
    for B in BUDGETS:
        hit = [r for r in rows if int(float(r["budget_pct"])) == B]
        if len(hit) != 1 or hit[0]["map"] != mp:
            raise SystemExit(f"{path}: not one framework row of {mp} at {B} %")
        r = hit[0]
        l1 = sorted(int(x) for x in r["level1_layers"].split())
        l2 = sorted(int(x) for x in r["level2_layers"].split())
        levels = {l: 2 for l in l2}
        levels.update({l: 1 for l in l1})
        out[B] = {"level1_layers": l1, "level2_layers": l2, "levels": levels,
                  "added_cycles_pct_csv": float(r["added_cycles_pct"]), "removal_csv": float(r["removal"])}
    return out


def sched_table(rep: dict, df: str, v: dict) -> list[dict]:
    """Per layer, what aceschedule.table_from_acefit keeps: cycles, level-2 availability and cost, F."""
    R = int(rep["pe"])
    tab = []
    for t in rep["layers"]:
        l = int(t["layer"])
        u = min(int(t["gemm_M"]), R)
        avail = df in ("IS", "OS") and u <= R - u
        tab.append({"layer": l, "cycles": int(t["cycles"]), "rung2_cycles": int(t["tiles"]) if avail else 0,
                    "avail": avail, "one_row": u == 1, "F": v["F_layer"][l],
                    "F_weight": v["F_layer_register"][l][WEIGHT]})
    return tab


def added_cycles(tab: list[dict], levels: dict) -> int:
    """Level 1 runs the layer twice; level 2 delays every input load of the layer by one cycle."""
    return sum(t["cycles"] if levels.get(t["layer"], 0) == 1 else
               (t["rung2_cycles"] if levels.get(t["layer"], 0) == 2 else 0) for t in tab)


def select_framework(tab: list[dict], budget: float) -> list[int]:
    """Policy "framework" of schedule.select: the level-1 subset of largest removal within the budget."""
    cand = [t for t in tab if not (t["avail"] and t["one_row"])]
    if len(cand) > 22:
        raise SystemExit(f"{len(cand)} candidate layers: too many for the exhaustive subset search")
    best, best_v, best_c = [], -1.0, 0
    for mask in range(1 << len(cand)):
        pick = [t for i, t in enumerate(cand) if (mask >> i) & 1]
        c = sum(t["cycles"] - t["rung2_cycles"] for t in pick)
        v = sum(t["F_weight"] if t["avail"] else t["F"] for t in pick)
        if c <= budget and (v > best_v * (1 + 1e-12) or (v >= best_v * (1 - 1e-12) and c < best_c)):
            best, best_v, best_c = [t["layer"] for t in pick], v, c
    return sorted(best)


def reselect(tab: list[dict], n_run: int) -> dict:
    """Level 2 wherever available, then the level-1 subset of every budget, as aceschedule does."""
    c2 = added_cycles(tab, {t["layer"]: 2 for t in tab if t["avail"]})
    return {B: select_framework(tab, B / 100.0 * n_run - c2) for B in BUDGETS}


def levels_cell(levels: dict) -> str:
    return " ".join(f"{l}^{v}" for l, v in sorted(levels.items())) or "none"


def interval(ci: list[float], fmt: str = ".4g") -> str:
    return f"[{ci[0]:{fmt}}, {ci[1]:{fmt}}]"


def network(accw: Path, net: str, df: str, pe: int, K: int, rate: float, fclk: float, B: int, seed: int,
            chk: Checks) -> dict:
    mp, W = f"{net}_{df}", ACC_WIDTH[df]
    src = accw / f"acefit_w_{net}" / f"acefit_{mp}_PE{pe}.json"
    csvp = accw / f"acefit_w_{net}" / "schedule" / f"acebudget_{mp}_PE{pe}.csv"
    pfp = accw / "pefit_w" / f"pefit_{mp}_PE{pe}.json"
    rep = json.loads(src.read_text())
    pf = json.loads(pfp.read_text())
    if rep["map"] != mp or int(rep["pe"]) != pe or pf["map"] != mp or int(pf["pe"]) != pe:
        raise SystemExit(f"{mp}: {src} or {pfp} belongs to another map or array")
    if (pf.get("pop_dir"), pf.get("gate_dir")) != ("acepop8", "acegate8"):
        raise SystemExit(f"{pfp}: split of {pf.get('pop_dir')} and {pf.get('gate_dir')}, not of the W-bit blocks")
    L, P, n_run, fit_bit = len(rep["layers"]), pe * pe, int(rep["n_run"]), float(rep["fit_bit"])
    if [int(t["layer"]) for t in rep["layers"]] != list(range(L)):
        raise SystemExit(f"{src}: layers are not numbered 0 to {L - 1}")
    if sum(int(t["cycles"]) for t in rep["layers"]) != n_run:
        raise SystemExit(f"{src}: the layer cycles do not sum to N_run")

    def fit10(F: float) -> float:
        return fit_bit * rate / fclk * F

    def fit_sa(F: float) -> float:
        return fit_bit * F / n_run

    print(f"== {mp}: W = {W}, N_run = {n_run}, {L} layers, roots {', '.join(rep['roots'])}", flush=True)
    strata, nfiles = load_strata(rep, df, W)
    sets = paper_sets(csvp, mp)
    crit = [(int(r), int(c)) for r, c in pf["critical_pes"]]
    if len(crit) != K:
        raise SystemExit(f"{pfp}: {len(crit)} critical PEs, K = {K}")
    crit_idx = [r * pe + c for r, c in crit]
    preds = {str(Bd): schedule_pred(st["levels"]) for Bd, st in sets.items()}
    preds["tmr"] = tmr_pred(crit_idx)
    stream = zlib.crc32(mp.encode())
    nl = variant([s for s in strata if not s.load], L, P, preds, fit10, fit_sa, B,
                 np.random.default_rng([seed, stream, 0]))
    wl = variant(strata, L, P, preds, fit10, fit_sa, B, np.random.default_rng([seed, stream, 1]))
    tab = {"without_load": sched_table(rep, df, nl), "with_load": sched_table(rep, df, wl)}
    for st in sets.values():
        st["added_cycles_pct"] = 100.0 * added_cycles(tab["with_load"], st["levels"]) / n_run
    resel = {name: reselect(t, n_run) for name, t in tab.items()}
    top = {name: [int(i) for i in np.argsort(np.asarray(v["F_pe"]))[::-1][:K]]
           for name, v in (("without_load", nl), ("with_load", wl))}

    chk.close(mp, "F with the load stratum = acefit fail_bitcycles_per_inference", wl["F_total"],
              rep["fail_bitcycles_per_inference"])
    chk.allclose(mp, "layer F with the load stratum = acefit", wl["F_layer"],
                 [t["fail_bitcycles_per_inference"] for t in rep["layers"]])
    chk.allclose(mp, "layer F without the load stratum = acefit (fit_rel - fit_rel_gate) N_run", nl["F_layer"],
                 [(t["fit_rel"] - t["fit_rel_gate"]) * n_run for t in rep["layers"]])
    chk.allclose(mp, "PE F with the load stratum = pe_fit pe_fit_abs N_run / FIT_bit", wl["F_pe"],
                 np.asarray(pf["pe_fit_abs"], np.float64).ravel() * n_run / fit_bit)
    chk.close(mp, "PE F without the load stratum sums to F", float(np.sum(nl["F_pe"])), nl["F_total"])
    idle = sorted(t["layer"] for t in tab["with_load"] if t["avail"])
    for Bd, st in sets.items():
        chk.add(mp, f"schedule {Bd} %: level-2 layers of the CSV = layers with enough idle rows",
                st["level2_layers"], idle, st["level2_layers"] == idle)
        chk.add(mp, f"schedule {Bd} %: level-1 layers reselected with the load stratum = CSV",
                resel["with_load"][Bd], st["level1_layers"], resel["with_load"][Bd] == st["level1_layers"])
        chk.close(mp, f"schedule {Bd} %: added cycles (%) = CSV", st["added_cycles_pct"], st["added_cycles_pct_csv"],
                  rtol=0.0, atol=5e-5 * (1 + 1e-9))
        chk.close(mp, f"schedule {Bd} %: removed fraction with the load stratum = CSV",
                  wl["schedule"][str(Bd)]["removed_fraction"], st["removal_csv"], rtol=0.0, atol=5e-7 * (1 + 1e-9))
    chk.add(mp, "critical set with the load stratum (top K of the PE F) = pe_fit", sorted(top["with_load"]),
            sorted(crit_idx), set(top["with_load"]) == set(crit_idx))
    chk.close(mp, "TMR removed fraction with the load stratum = pe_fit critical_share",
              wl["tmr"]["removed_fraction"], pf["critical_share"])
    pp = PAPER.get((net, df))
    if pp is not None:
        chk.rounds(mp, "tab_tradeoff: FIT without protection (1e-6)", wl["FIT10_e-6"], pp["fit"])
        for Bd in BUDGETS:
            cyc, fit, frac = pp["sched"][Bd]
            s = wl["schedule"][str(Bd)]
            chk.rounds(mp, f"tab_tradeoff: schedule {Bd} %, cycles (%)", sets[Bd]["added_cycles_pct"], cyc)
            chk.rounds(mp, f"tab_tradeoff: schedule {Bd} %, removed fraction", s["removed_fraction"], frac)
            chk.rounds(mp, f"tab_tradeoff: schedule {Bd} %, FIT (1e-6)", s["FIT10_residual_e-6"], fit)
        fit, share = pp["tmr"]
        chk.add(mp, "tab_tradeoff: critical set", crit, list(pp["crit"]), set(crit) == set(pp["crit"]))
        chk.rounds(mp, "tab_tradeoff: TMR of the critical set, removed fraction (top-5 share)",
                   wl["tmr"]["removed_fraction"], share)
        chk.rounds(mp, "tab_tradeoff: TMR of the critical set, FIT (1e-6)", wl["tmr"]["FIT10_residual_e-6"], fit)
    if (net, df) in BOARD:
        chk.rounds(mp, "tab_board: framework FIT without the load stratum (1e-4, full utilization)",
                   nl["FIT_SA_e-4"], BOARD[(net, df)])

    a_lo, a_hi = (x * n_run for x in rep["fit_rel_total_ci95"])
    print(f"  with the load stratum, bootstrap 95 % interval of F {interval(wl['F_total_ci95'], '.6g')}, "
          f"acefit's [{a_lo:.6g}, {a_hi:.6g}] (other random draws)", flush=True)
    print(f"  without the load stratum: F = {nl['F_total']:.6g} {interval(nl['F_total_ci95'], '.6g')} "
          f"(bootstrap se {nl['F_total_boot_se']:.3g}), FIT10 = {nl['FIT10_e-6']:.4g}e-6 "
          f"{interval(nl['FIT10_ci95_e-6'])}; the load stratum is {100 * wl['load_share']:.3f} % of "
          f"F = {wl['F_total']:.6g} with it", flush=True)
    for Bd, st in sets.items():
        s = nl["schedule"][str(Bd)]
        cell = levels_cell(st["levels"])
        print(f"  schedule {Bd} % [{cell}], +{st['added_cycles_pct']:.2f} % cycles: removes {s['F_removed']:.6g} "
              f"{interval(s['F_removed_ci95'], '.6g')} ({100 * s['removed_fraction']:.2f} %), residual FIT10 "
              f"{s['FIT10_residual_e-6']:.4g}e-6 {interval(s['FIT10_residual_ci95_e-6'])}; level 1 reselected "
              f"without the load stratum: {resel['without_load'][Bd]}", flush=True)
    t = nl["tmr"]
    crit_txt = " ".join(f"({r};{c})" for r, c in crit)
    top_txt = " ".join(f"({i // pe};{i % pe})" for i in top["without_load"])
    print(f"  TMR {crit_txt}: removes {t['F_removed']:.6g} {interval(t['F_removed_ci95'], '.6g')} "
          f"({100 * t['removed_fraction']:.2f} %), residual FIT10 {t['FIT10_residual_e-6']:.4g}e-6 "
          f"{interval(t['FIT10_residual_ci95_e-6'])}; top {K} without the load stratum: {top_txt}", flush=True)

    one_row = {t["layer"]: t["one_row"] for t in tab["with_load"]}
    sched_sets = {str(Bd): {"policy": "framework", "budget_pct": Bd, "level1_layers": st["level1_layers"],
                            "level2_layers": st["level2_layers"],
                            "levels": {str(l): v for l, v in sorted(st["levels"].items())},
                            "l2_weight_residual": sorted(l for l, v in st["levels"].items()
                                                         if v == 2 and not one_row[l]),
                            "added_cycles_pct": st["added_cycles_pct"]} for Bd, st in sets.items()}
    return {
        "map": mp, "network": net, "dataflow": df, "pe_rows": pe, "pe_cols": pe, "acc_width": W, "n_run": n_run,
        "fit_bit": fit_bit, "rate_per_s": rate, "f_clk_hz": fclk, "FIT10_per_failing_bitcycle": fit10(1.0),
        "pe_index": f"r * {pe} + c", "registers": list(NAMES), "layers": L,
        "bootstrap": {"replicates": B, "seed": seed,
                      "rng": f"numpy default_rng([seed, crc32(map) = {stream}, 0 without / 1 with the load stratum])",
                      "resampling": "drawn samples with replacement within each stratum (layer, register; "
                                    "load interval of a layer)", "interval": "2.5 and 97.5 % percentiles"},
        "inputs": {"acefit": str(src), "schedule_csv": str(csvp), "pefit": str(pfp), "roots": list(rep["roots"]),
                   "npz_blocks": nfiles},
        "samples": {"compute_edges": int(sum(s.n for s in strata if not s.load)),
                    "load_interval": int(sum(s.n for s in strata if s.load))},
        "protected_sets": {"schedule": sched_sets,
                           "tmr": {"K": K, "pes": [list(x) for x in crit], "pe_index": crit_idx}},
        "without_load": nl,
        "with_load": wl,
        "reselected_without_load": {
            "schedule": {str(Bd): {"level1_layers": resel["without_load"][Bd],
                                   "same_as_protected_set": resel["without_load"][Bd] == sets[Bd]["level1_layers"]}
                         for Bd in BUDGETS},
            "critical_pes": [[i // pe, i % pe] for i in top["without_load"]],
            "critical_same_as_protected_set": set(top["without_load"]) == set(crit_idx)},
        "checks_ok": all(c["ok"] for c in chk.rows if c["map"] == mp),
    }


def summary_row(r: dict) -> dict:
    nl, wl, ps = r["without_load"], r["with_load"], r["protected_sets"]
    row = {"network": r["network"], "dataflow": r["dataflow"], "acc_width": r["acc_width"], "n_run": r["n_run"],
           "F": f"{nl['F_total']:.6g}", "F_boot_se": f"{nl['F_total_boot_se']:.4g}",
           "F_ci95_lo": f"{nl['F_total_ci95'][0]:.6g}", "F_ci95_hi": f"{nl['F_total_ci95'][1]:.6g}",
           "FIT10_e-6": f"{nl['FIT10_e-6']:.6g}", "FIT10_ci95_lo_e-6": f"{nl['FIT10_ci95_e-6'][0]:.6g}",
           "FIT10_ci95_hi_e-6": f"{nl['FIT10_ci95_e-6'][1]:.6g}", "F_with_load": f"{wl['F_total']:.6g}",
           "FIT10_with_load_e-6": f"{wl['FIT10_e-6']:.6g}", "load_share": f"{wl['load_share']:.6f}"}
    parts = [(f"sched{Bd}", ps["schedule"][str(Bd)], nl["schedule"][str(Bd)]) for Bd in BUDGETS]
    parts.append(("tmr", ps["tmr"], nl["tmr"]))
    for key, st, s in parts:
        if key == "tmr":
            row["tmr_pes"] = " ".join(f"({x};{y})" for x, y in st["pes"])
        else:
            row[f"{key}_level1"] = " ".join(map(str, st["level1_layers"]))
            row[f"{key}_level2"] = " ".join(map(str, st["level2_layers"]))
            row[f"{key}_added_cycles_pct"] = f"{st['added_cycles_pct']:.4f}"
        row[f"{key}_F_removed"] = f"{s['F_removed']:.6g}"
        row[f"{key}_F_removed_boot_se"] = f"{s['F_removed_boot_se']:.4g}"
        row[f"{key}_F_removed_ci95_lo"] = f"{s['F_removed_ci95'][0]:.6g}"
        row[f"{key}_F_removed_ci95_hi"] = f"{s['F_removed_ci95'][1]:.6g}"
        row[f"{key}_removed_fraction"] = f"{s['removed_fraction']:.6f}"
        row[f"{key}_F_residual"] = f"{s['F_residual']:.6g}"
        row[f"{key}_F_residual_boot_se"] = f"{s['F_residual_boot_se']:.4g}"
        row[f"{key}_FIT10_residual_e-6"] = f"{s['FIT10_residual_e-6']:.6g}"
        row[f"{key}_FIT10_residual_ci95_lo_e-6"] = f"{s['FIT10_residual_ci95_e-6'][0]:.6g}"
        row[f"{key}_FIT10_residual_ci95_hi_e-6"] = f"{s['FIT10_residual_ci95_e-6'][1]:.6g}"
    row["checks_ok"] = int(r["checks_ok"])
    return row


def agg_entry(r: dict) -> dict:
    """One network of fw_space.json: the values without the load stratum, named as mc_agg.py reads them."""
    nl, ps = r["without_load"], r["protected_sets"]

    def prot(s: dict, arg: str) -> dict:
        return {"arg": arg, "removed_F": s["F_removed"], "removed_F_se": s["F_removed_boot_se"],
                "removed_F_ci95": s["F_removed_ci95"], "residual_F": s["F_residual"],
                "residual_F_se": s["F_residual_boot_se"], "residual_F_ci95": s["F_residual_ci95"],
                "removed_fraction": s["removed_fraction"], "removed_fraction_ci95": s["removed_fraction_ci95"],
                "residual_fit10_e6": s["FIT10_residual_e-6"], "residual_fit10_ci95_e6": s["FIT10_residual_ci95_e-6"]}

    e = {"df": r["dataflow"], "acc_bits": r["acc_width"], "n_run": r["n_run"], "checks_ok": r["checks_ok"],
         "total_F": nl["F_total"], "total_F_se": nl["F_total_boot_se"], "total_F_ci95": nl["F_total_ci95"],
         "total_fit10_e6": nl["FIT10_e-6"], "total_fit10_ci95_e6": nl["FIT10_ci95_e-6"],
         "layer_F": nl["F_layer"], "layer_F_se": nl["F_layer_boot_se"], "layer_F_ci95": nl["F_layer_ci95"],
         "pe_F": nl["F_pe"], "pe_F_se": nl["F_pe_boot_se"], "pe_F_ci95": nl["F_pe_ci95"], "pe_index": r["pe_index"]}
    for Bd in BUDGETS:
        st = ps["schedule"][str(Bd)]
        arg = ",".join(f"{l}:{v}" for l, v in sorted((int(x), y) for x, y in st["levels"].items()))
        e[f"sched{Bd}"] = prot(nl["schedule"][str(Bd)], arg)
        e[f"sched{Bd}"]["l2_weight_residual"] = st["l2_weight_residual"]
    tm = ps["tmr"]
    e[f"tmr{tm['K']}"] = prot(nl["tmr"], ";".join(f"{x},{y}" for x, y in tm["pes"]))
    return e


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--accw", required=True,
                    help="run root of the W-bit Stage-2 populations, holding acefit_w_<net>/, pefit_w/ and pop/")
    ap.add_argument("--configs", default=",".join(SELECTED), help="comma list of network:dataflow")
    ap.add_argument("--pe", type=int, default=8)
    ap.add_argument("--k", type=int, default=5, help="size of the critical set")
    ap.add_argument("--rate", type=float, default=10.0, help="inferences per second")
    ap.add_argument("--fclk", type=float, default=100e6)
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    accw, out = Path(a.accw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"inputs {accw}, numpy {np.__version__}, configurations {a.configs}, bootstrap {a.boot} "
          f"replicates seed {a.seed}", flush=True)
    chk = Checks()
    rows, agg = [], {}
    for item in [x for x in a.configs.split(",") if x]:
        net, df = item.split(":")
        r = network(accw, net, df, a.pe, a.k, a.rate, a.fclk, a.boot, a.seed, chk)
        r["numpy"] = np.__version__
        (out / f"fw_space_{net}_{df}.json").write_text(json.dumps(r, indent=1))
        rows.append(summary_row(r))
        agg[net] = agg_entry(r)
    (out / "fw_space.json").write_text(json.dumps(agg, indent=1))
    with (out / "fw_space_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out / "fw_space_checks.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["map", "check", "mine", "ref", "ok"])
        w.writeheader()
        w.writerows(chk.rows)
    bad = [c for c in chk.rows if not c["ok"]]
    print(f"{len(chk.rows)} checks, {len(bad)} failed", flush=True)
    for c in bad:
        print(f"  FAIL {c['map']}: {c['check']}: {c['mine']} vs {c['ref']}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
