"""Per-layer FIT of one network from its ACE samples (``phase2.seuline.acepop``).

For a map (network, dataflow, array) and each layer ``l``

    FIT_l / FIT_bit = sum_g (N_ace_lg / N_run) * mean_{i in g} k_i

over the registers g (input, weight, accumulator), with ``N_ace_lg`` the layer's ACE
register-cycles of register g (exact, from the schedule), ``N_run`` the cycles of one
inference (the layers' T_map totals) and ``k_i`` the failing single-bit upsets of
sample ``i`` (operand 0..8 at the value's sign, accumulator 0..32 at the latched MAC's
sign). Samples are uniform over the ACE set, so each register's mean is unbiased and,
its population being known exactly, the register split is a post-stratification;
several roots of the same map (a top-up with another seed) are pooled. The held
register in the load / clear cycle of every pass (``acepop gate``: WS weight, IS input,
OS accumulator), which the injector cannot flip, is one more stratum of that register.

Reported per layer: FIT_l with a 95 % bootstrap interval (resampling within each
register), the same for the map total, UR_l (some bit fails) with its Clopper-Pearson
interval, the register split, the ACE bit-cycles, the library population's FIT (the
library holds the ACE register-cycles flagged lib-live; its other rows are never ACE,
hence never fail), and the layer's cycles, input loads and GEMM rows from its T_map.
With ``--rowsample``, N_ace / N_lib against the library's summed residency. The
bootstrap draws per layer and register go to ``acefit_<map>_PE<n>_boot.npz`` for the
schedule's intervals. Absolute FIT uses ``--fit-bit``.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

NAMES = ("input", "weight", "partial_sum")
WIDTH = (8, 8, 32)
CMP_COLS = ("samples", "failing_int8", "failing_f2", "samples_disagree", "bits_int8_only", "bits_f2_only",
            "gate_samples", "gate_failing_int8", "gate_failing_f2", "gate_samples_disagree", "gate_bits_int8_only",
            "gate_bits_f2_only")


def popcount(x) -> np.ndarray:
    x = np.asarray(x, np.uint64)
    c = np.zeros(x.shape, np.int64)
    for b in range(32):
        c += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    return c


def _binom_cdf(k: int, n: int, p: float, lf: np.ndarray) -> float:
    """P(X <= k), X ~ Bin(n, p), summed in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    j = np.arange(k + 1)
    lp = lf[n] - lf[j] - lf[n - j] + j * np.log(p) + (n - j) * np.log1p(-p)
    m = lp.max()
    return float(min(1.0, np.exp(m) * np.exp(lp - m).sum()))


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact binomial interval by bisection on the binomial tails (no scipy on the cluster env)."""
    lf = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])

    def solve(f, increasing: bool) -> float:
        a, b = 0.0, 1.0
        for _ in range(100):
            c = 0.5 * (a + b)
            if (f(c) < alpha / 2) == increasing:
                a = c
            else:
                b = c
        return 0.5 * (a + b)

    lo = 0.0 if k == 0 else solve(lambda p: 1.0 - _binom_cdf(k - 1, n, p, lf), True)
    hi = 1.0 if k == n else solve(lambda p: _binom_cdf(k, n, p, lf), False)
    return lo, hi


def boot_means(x: np.ndarray, rng, B: int, chunk: int = 100) -> np.ndarray:
    m = np.empty(B)
    for s in range(0, B, chunk):
        e = min(B, s + chunk)
        m[s:e] = x[rng.integers(0, x.size, size=(e - s, x.size))].mean(axis=1)
    return m


def q95(m: np.ndarray):
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def load_layer(roots, mp: str, l: int, sub: str = "acepop"):
    zs = []
    for root in roots:
        zs += [np.load(f) for f in sorted(glob.glob(f"{root}/{mp}/{sub}/L{l:02d}_b*.npz"))]
    if not zs:
        return None
    n_ace = zs[0]["n_ace_per_register"]
    for z in zs[1:]:
        if not np.array_equal(z["n_ace_per_register"], n_ace):
            raise ValueError(f"{mp} L{l}: roots disagree on the ACE count")
    keys = ["reg", "lib", "fail_exact", "any_nfail"]
    if all("fail_f2" in z.files for z in zs):
        keys.append("fail_f2")
    cat = {k: np.concatenate([z[k] for z in zs]) for k in keys}
    return cat, n_ace.astype(np.int64)


def load_gate(roots, mp: str, l: int, sub: str = "acegate"):
    """The load / clear-cycle stratum of a layer (``acepop gate``): failing-bit counts, population, register."""
    zs = []
    for root in roots:
        zs += [np.load(f) for f in sorted(glob.glob(f"{root}/{mp}/{sub}/L{l:02d}_b*.npz"))]
    if not zs:
        return None
    n_gate, held = int(zs[0]["n_gate"]), int(zs[0]["held_register"])
    if any(int(z["n_gate"]) != n_gate or int(z["held_register"]) != held for z in zs[1:]):
        raise ValueError(f"{mp} L{l}: gate blocks disagree on the population")
    f2 = (np.concatenate([z["fail_f2"] for z in zs]).astype(np.int64)
          if all("fail_f2" in z.files for z in zs) else None)
    return np.concatenate([z["fail_exact"] for z in zs]).astype(np.int64), n_gate, held, f2


def tmap_meta(tmap_root: str, mp: str, R: int, l: int) -> dict:
    from phase1.profiling.tmap import TMap

    t = TMap.from_json(sorted(Path(tmap_root, f"{mp}_PE{R}x{R}").glob(f"L{l:02d}_*.json.gz"))[0])
    pcc = list(t.meta.get("pass_cycle_counts", []))
    n = int(t.meta.get("total_cycles", sum(pcc)))
    if n <= 0 or not pcc or n != sum(pcc):
        raise ValueError(f"{mp} L{l}: T_map cycles {n} vs passes {sum(pcc)} ({len(pcc)} passes)")
    return {"cycles": n, "tiles": len(pcc), "gemm_M": int(t.meta["gemm_M"]), "gemm_N": int(t.meta["gemm_N"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--dfs", default="IS,OS,WS")
    ap.add_argument("--pe", type=int, default=8)
    ap.add_argument("--roots", required=True, help="comma list of acepop run roots")
    ap.add_argument("--tmap-root", required=True)
    ap.add_argument("--rowsample", default="", help="F1 rowsample root (library N_rc)")
    ap.add_argument("--pop-dir", default="acepop", help="sample subdirectory: acepop (F2 judge) or acepop8 (INT8 chain)")
    ap.add_argument("--gate-dir", default="acegate", help="acegate or acegate8")
    ap.add_argument("--allow-no-gate", action="store_true",
                    help="accept layers without the load / clear-cycle stratum (FIT then misses it)")
    ap.add_argument("--fit-bit", type=float, default=9.09e-5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    roots = [r for r in a.roots.split(",") if r]
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_csv, cmp_rows = [], []
    for df in a.dfs.split(","):
        mp = f"{a.model}_{df}"
        layers = []
        l = 0
        while True:
            got = load_layer(roots, mp, l, a.pop_dir)
            if got is None:
                break
            layers.append((l,) + got)
            l += 1
        if not layers:
            continue
        metas = [tmap_meta(a.tmap_root, mp, a.pe, l) for l, _c, _n in layers]
        n_run = sum(m["cycles"] for m in metas)
        n_lib = None
        if a.rowsample:
            n_lib = np.load(Path(a.rowsample) / "samples" / f"samples_{mp}.npz")["N_rc"]
        rep_layers = []
        draws = np.zeros((a.boot, len(layers), 3))
        tot = {"fit": 0.0, "fit_lib": 0.0, "fail_bitcycles": 0.0}
        for (l, cat, n_ace), meta in zip(layers, metas):
            k = popcount(cat["fail_exact"])
            lib = cat["lib"].astype(bool)
            reg = cat["reg"].astype(np.int64)
            some = k > 0
            split, fit, fit_lib = {}, 0.0, 0.0
            for g, nm in enumerate(NAMES):
                m = reg == g
                if n_ace[g] and not m.any():
                    raise ValueError(f"{mp} L{l}: {n_ace[g]} ACE {nm} register-cycles and no sample")
                w = n_ace[g] / n_run
                mk = float(k[m].mean()) if m.any() else 0.0
                if m.any():
                    draws[:, l, g] = w * boot_means(k[m].astype(np.float64), rng, a.boot)
                fit += w * mk
                fit_lib += w * (float((k[m] * lib[m]).mean()) if m.any() else 0.0)
                split[nm] = {"n_ace": int(n_ace[g]), "ace_bitcycles": int(n_ace[g] * WIDTH[g]),
                             "samples": int(m.sum()), "mean_k": mk, "fit_rel": w * mk,
                             "fit_rel_ci95": q95(draws[:, l, g]), "ur": float(some[m].mean()) if m.any() else 0.0,
                             "share_lib": float(lib[m].mean()) if m.any() else 0.0}
                if n_lib is not None:
                    split[nm]["n_lib"] = float(n_lib[l][g])
                    split[nm]["n_ace_over_n_lib"] = float(n_ace[g] / n_lib[l][g]) if n_lib[l][g] else None
            gate = load_gate(roots, mp, l, a.gate_dir)
            if gate is None and not a.allow_no_gate:
                raise ValueError(f"{mp} L{l}: no load / clear-cycle stratum (acepop gate)")
            n_gate, fit_gate = 0, 0.0
            two = "fail_f2" in cat
            if two:
                # The second judge on the same samples and deltas: the exact engine's F2 (float twin + rails).
                e8, e2 = cat["fail_exact"].astype(np.int64), cat["fail_f2"].astype(np.int64)
                k2 = popcount(e2)
                fit2 = sum(n_ace[g] / n_run * float(k2[reg == g].mean()) for g in range(3) if (reg == g).any())
                cmp = {"samples": int(k.size), "failing_int8": int((e8 != 0).sum()), "failing_f2": int((e2 != 0).sum()),
                       "samples_disagree": int((e8 != e2).sum()), "bits_int8_only": int(popcount(e8 & ~e2).sum()),
                       "bits_f2_only": int(popcount(e2 & ~e8).sum())}
            if gate is not None:
                eg, n_gate, held, eg2 = gate
                kg = popcount(eg)
                w = n_gate / n_run
                if two and eg2 is not None:
                    fit2 += w * float(popcount(eg2).mean())
                    for key, v in (("gate_samples", int(eg.size)), ("gate_failing_int8", int((eg != 0).sum())),
                                   ("gate_failing_f2", int((eg2 != 0).sum())),
                                   ("gate_samples_disagree", int((eg != eg2).sum())),
                                   ("gate_bits_int8_only", int(popcount(eg & ~eg2).sum())),
                                   ("gate_bits_f2_only", int(popcount(eg2 & ~eg).sum()))):
                        cmp[key] = v
                fit_gate = w * float(kg.mean())
                draws[:, l, held] += w * boot_means(kg.astype(np.float64), rng, a.boot)
                fit += fit_gate
                s = split[NAMES[held]]
                s.update(n_gate=n_gate, gate_samples=int(kg.size), gate_mean_k=float(kg.mean()),
                         gate_fit_rel=fit_gate, gate_ur=float((kg > 0).mean()))
                s["fit_rel"] += fit_gate
                s["fit_rel_ci95"] = q95(draws[:, l, held])
                s["ace_bitcycles"] += n_gate * WIDTH[held]
            N = int(n_ace.sum())
            ur_lo, ur_hi = clopper_pearson(int(some.sum()), int(k.size))
            ci = q95(draws[:, l, :].sum(1))
            r = {"layer": l, **meta, "samples": int(k.size), "n_ace": N, "n_gate": n_gate,
                 "fit_rel_gate": fit_gate,
                 "ace_bitcycles": int(sum(split[nm]["ace_bitcycles"] for nm in NAMES)),
                 "fit_rel": fit, "fit_rel_ci95": ci, "fit_abs": fit * a.fit_bit,
                 "fit_abs_ci95": [x * a.fit_bit for x in ci],
                 "ur": float(some.mean()), "ur_cp95": [ur_lo, ur_hi],
                 "fit_rel_unstratified": N / n_run * float(k.mean()) + fit_gate,
                 "fit_rel_library": fit_lib, "share_lib_in_ace": float(lib.mean()),
                 "fail_bitcycles_per_inference": fit * n_run, "registers": split}
            if two:
                r["second_judge"] = {"judge": "f2_float_twin_rails", "fit_rel": fit2, **cmp}
                cmp_rows.append(f"{a.model},{df},{a.pe},{l},{fit:.6g},{fit2:.6g}," + ",".join(
                    str(cmp.get(c, "")) for c in CMP_COLS))
            rep_layers.append(r)
            tot["fit"] += fit
            tot["fit_lib"] += fit_lib
            tot["fail_bitcycles"] += fit * n_run
            rows_csv.append(f"{a.model},{df},{a.pe},{l},{meta['cycles']},{N},{k.size},{fit:.6g},{ci[0]:.6g},"
                            f"{ci[1]:.6g},{fit * a.fit_bit:.6g},{some.mean():.6g},{ur_lo:.6g},{ur_hi:.6g},"
                            f"{fit_lib:.6g}," + ",".join(f"{split[nm]['fit_rel']:.6g}" for nm in NAMES))
        fs = [r["fit_rel"] for r in rep_layers]
        tci = q95(draws.sum(axis=(1, 2)))
        rep = {"map": mp, "pe": a.pe, "n_run": n_run, "fit_bit": a.fit_bit, "roots": roots,
               "fit_rel_total": tot["fit"], "fit_rel_total_ci95": tci,
               "fit_abs_total": tot["fit"] * a.fit_bit, "fit_abs_total_ci95": [x * a.fit_bit for x in tci],
               "fit_rel_total_library": tot["fit_lib"], "fail_bitcycles_per_inference": tot["fail_bitcycles"],
               "register_totals": {nm: sum(r["registers"][nm]["fit_rel"] for r in rep_layers) for nm in NAMES},
               "layer_ranking": [int(i) for i in np.argsort(fs)[::-1]], "layers": rep_layers}
        if all("second_judge" in r for r in rep_layers):
            rep["fit_rel_total_second_judge"] = sum(r["second_judge"]["fit_rel"] for r in rep_layers)
        (out / f"acefit_{mp}_PE{a.pe}.json").write_text(json.dumps(rep, indent=1))
        np.savez_compressed(out / f"acefit_{mp}_PE{a.pe}_boot.npz", draws=draws, registers=np.array(NAMES))
        print(json.dumps({k: v for k, v in rep.items() if k != "layers"}))
    hdr = ("model,df,pe,layer,cycles,n_ace,samples,fit_rel,fit_rel_lo,fit_rel_hi,fit_abs,ur,ur_lo,ur_hi,"
           "fit_rel_library,fit_input,fit_weight,fit_psum")
    (out / f"acefit_{a.model}_PE{a.pe}.csv").write_text(hdr + "\n" + "\n".join(rows_csv) + "\n")
    if cmp_rows:
        (out / f"judge_compare_{a.model}_PE{a.pe}.csv").write_text(
            "model,df,pe,layer,fit_rel_int8,fit_rel_f2," + ",".join(CMP_COLS) + "\n" + "\n".join(cmp_rows) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
