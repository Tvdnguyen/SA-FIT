"""Monte Carlo shards (fv_mc.py) into the FIT of each network, layer and PE, and of each protection.

Uniform shards of one network are one uniform sample of the injector's fault space S (bit-cycles of
one inference): with k failing samples out of n, the failing bit-cycles are F = (k / n) S, with the
95 % Clopper-Pearson interval of k / n. A protection removes the failures that fall in its group X
(layers of the schedule, flip-flops of the hardened PEs), F_X = (k_X / n) S, and leaves F - F_X plus
whatever fails on the protected design in its own stratum (tmr / sched shards: k' of n' samples of a
stratum of size S', i.e. (k' / n') S'). FIT at f inferences per second and f_clk: FIT_bit f / f_clk F.

python mc_agg.py --roots runs/.../mc_uniform_w1,... --sets sets.json [--fw fw_space.json] --out mc.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

FIT_BIT = 9.09e-5
F_INF, F_CLK = 10.0, 1e8


def cp(k: int, n: int, alpha: float = 0.05):
    """Clopper-Pearson interval of k / n (bisection on the binomial tails, numpy only)."""
    if n == 0:
        return 0.0, 1.0
    lf = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1, dtype=np.float64)))])

    def cdf(kk, p):
        if kk < 0:
            return 0.0
        if kk >= n:
            return 1.0
        # sum over j <= kk; for large n use the complement when kk is large
        j = np.arange(kk + 1)
        lp = lf[n] - lf[j] - lf[n - j] + j * math.log(p) + (n - j) * math.log1p(-p)
        m = lp.max()
        return float(min(1.0, math.exp(m) * np.exp(lp - m).sum()))

    def solve(f, increasing):
        a, b = 0.0, 1.0
        for _ in range(80):
            c = 0.5 * (a + b)
            if (f(c) < alpha / 2) == increasing:
                a = c
            else:
                b = c
        return 0.5 * (a + b)

    lo = 0.0 if k == 0 else solve(lambda p: 1.0 - cdf(k - 1, p), True)
    hi = 1.0 if k == n else solve(lambda p: cdf(k, p), False)
    return lo, hi


def fit10(F):
    return FIT_BIT * F_INF / F_CLK * F


def load_shards(roots, net):
    heads, cols = [], {}
    for root in roots:
        for f in sorted(glob.glob(str(Path(root) / net / "*.npz"))):
            z = np.load(f, allow_pickle=False)
            h = json.loads(str(z["head"]))
            h["file"] = f
            heads.append(h)
            if h["mode"] != "uniform":
                continue
            fl = z["fail"].astype(bool)
            for k in ("layer", "p", "r", "c", "reg", "bit", "cycle", "image", "changed"):
                cols.setdefault(k, []).append(z[k][fl])
    rows = {k: (np.concatenate(v) if v else np.zeros(0, np.int64)) for k, v in cols.items()}
    return heads, rows


def estimate(k, n, S):
    lo, hi = cp(k, n)
    p = k / n if n else 0.0
    F = p * S
    se = S * math.sqrt(max(p * (1 - p), 1e-300) / n) if n else float("inf")
    return {"k": int(k), "n": int(n), "F": F, "F_lo": lo * S, "F_hi": hi * S, "F_se": se,
            "fit10_e6": fit10(F) * 1e6, "fit10_lo_e6": fit10(lo * S) * 1e6, "fit10_hi_e6": fit10(hi * S) * 1e6}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", required=True, help="comma list of shard roots (each holds <net>/*.npz)")
    ap.add_argument("--sets", required=True, type=Path, help="protection sets per network")
    ap.add_argument("--fw", default="", help="framework values on the same space (fw_space.py output)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    roots = [r for r in a.roots.split(",") if r]
    sets = json.loads(a.sets.read_text())
    fw = json.loads(Path(a.fw).read_text()) if a.fw else {}
    rep = {}
    for net, cfg in sets.items():
        heads, rows = load_shards(roots, net)
        uni = [h for h in heads if h["mode"] == "uniform" and h["df"] == cfg["df"] and h["acc_bits"] == cfg["acc_bits"]]
        if not uni:
            continue
        S = {h["space_bitcycles"] for h in uni}
        if len(S) != 1:
            raise SystemExit(f"{net}: shards disagree on the fault space {S}")
        S = S.pop()
        n = sum(h["n"] for h in uni)
        k = sum(h["failures"] for h in uni)
        r = {"df": cfg["df"], "acc_bits": cfg["acc_bits"], "space_bitcycles": S, "shards": len(uni),
             "seeds": sorted({h["seed"] for h in uni}), "cpu_seconds": sum(h["seconds"] for h in uni),
             "changed": sum(h["changed"] for h in uni), "total": estimate(k, n, S)}
        L = rows["layer"].astype(np.int64)
        P = (rows["r"] * 8 + rows["c"]).astype(np.int64)
        r["by_layer"] = {int(l): estimate(int((L == l).sum()), n, S) for l in sorted(set(L.tolist()))}
        r["by_pe"] = np.bincount(P, minlength=64).tolist()
        r["by_register"] = np.bincount(rows["reg"].astype(np.int64), minlength=3).tolist()
        reg = rows["reg"].astype(np.int64)
        # failing bit-cycles per layer and register in units of flip-flops (F / N_run) need N_run;
        # here the counts and F, comparable with the framework's per-layer register split
        r["by_layer_reg"] = {int(l): [estimate(int(((L == l) & (reg == g)).sum()), n, S)["F"] for g in range(3)]
                             for l in sorted(set(L.tolist()))}
        r["by_layer_reg_k"] = {int(l): [int(((L == l) & (reg == g)).sum()) for g in range(3)]
                               for l in sorted(set(L.tolist()))}
        r["by_bit_psum"] = np.bincount(rows["bit"][reg == 2].astype(np.int64), minlength=32).tolist()
        r["cpu_seconds_all"] = sum(h["seconds"] for h in heads if h["mode"] != "replay")
        r["protections"] = {}
        for name, prot in cfg.get("protections", {}).items():
            if "layers" in prot:
                lv = {int(x.split(":")[0]): int(x.split(":")[1]) for x in prot["arg"].split(",")}
                if sorted(lv) != sorted(int(x) for x in prot["layers"]):
                    raise SystemExit(f"{net} {name}: layers {prot['layers']} differ from the schedule {prot['arg']}")
                inG = np.isin(L, list(lv))
                # The framework removes every sample of a level-1 layer and every non-weight sample of a
                # level-2 layer (fw_space.schedule_pred): a weight upset in row 0 streams into the copy
                # rows too, so that the two copies agree, and the weight-register FIT stays as residual.
                l2 = [l for l, v in lv.items() if v == 2]
                inX = inG & ~(np.isin(L, l2) & (reg == 1))
            else:
                inG = inX = np.isin(P, [int(rr) * 8 + int(cc) for rr, cc in prot["pes"]])
            kX, kG = int(inX.sum()), int(inG.sum())
            pr = {"group": prot, "removed": estimate(kX, n, S), "residual": estimate(k - kX, n, S),
                  "share_k": kX / k if k else 0.0, "share_cp": cp(kX, k) if k else (0.0, 1.0)}
            # The protected design: the failures outside the protected group, from the uniform sample,
            # plus those of the protected group on the protected design, from the tmr / sched shards,
            # whose stratum holds every flip-flop bit-cycle of the group (three copies under TMR, both
            # runs of a level-1 layer).
            mode = "tmr" if "pes" in prot else "sched"
            ph = [h for h in heads if h["mode"] == mode and h.get("hset" if mode == "tmr" else "schedule") == prot["arg"]]
            if ph:
                Sp = {h["space_bitcycles"] for h in ph}
                if len(Sp) != 1:
                    raise SystemExit(f"{net} {name}: protected shards disagree on their stratum {Sp}")
                Sp = Sp.pop()
                n2, k2 = sum(h["n"] for h in ph), sum(h["failures"] for h in ph)
                st = estimate(k2, n2, Sp)
                st.update({"space_bitcycles": Sp, "shards": len(ph), "changed": sum(h["changed"] for h in ph)})
                out_g = estimate(k - kG, n, S)
                pr["protected_stratum"] = st
                pr["outside_group"] = out_g
                pr["design_residual"] = {
                    "F": out_g["F"] + st["F"], "F_se": math.hypot(out_g["F_se"], st["F_se"]),
                    "F_hi": out_g["F_hi"] + st["F_hi"], "fit10_e6": fit10(out_g["F"] + st["F"]) * 1e6,
                    "fit10_hi_e6": fit10(out_g["F_hi"] + st["F_hi"]) * 1e6}
            f = fw.get(net, {}).get(name)
            if f:
                pr["framework"] = f
                for q in ("removed", "residual"):
                    if q + "_F" in f:
                        mc_F, mc_se = pr[q]["F"], pr[q]["F_se"]
                        fw_F, fw_se = f[q + "_F"], f.get(q + "_F_se", 0.0)
                        z = (mc_F - fw_F) / math.sqrt(mc_se ** 2 + fw_se ** 2) if (mc_se or fw_se) else 0.0
                        pr[q]["framework_F"] = fw_F
                        pr[q]["framework_inside_mc_ci"] = bool(pr[q]["F_lo"] <= fw_F <= pr[q]["F_hi"])
                        pr[q]["z"] = z
            r["protections"][name] = pr
        if net in fw and "total_F" in fw[net]:
            fw_F, fw_se = fw[net]["total_F"], fw[net].get("total_F_se", 0.0)
            t = r["total"]
            t["framework_F"] = fw_F
            t["framework_inside_mc_ci"] = bool(t["F_lo"] <= fw_F <= t["F_hi"])
            t["z"] = (t["F"] - fw_F) / math.sqrt(t["F_se"] ** 2 + fw_se ** 2) if (t["F_se"] or fw_se) else 0.0
        rep[net] = r
        tot = r["total"]
        print(f"{net} {cfg['df']}{cfg['acc_bits']}: n={n} k={k} FIT10={tot['fit10_e6']:.4g}e-6 "
              f"[{tot['fit10_lo_e6']:.4g}, {tot['fit10_hi_e6']:.4g}]", flush=True)
        for name, pr in r["protections"].items():
            print(f"   {name}: removed {pr['removed']['fit10_e6']:.4g}e-6 [{pr['removed']['fit10_lo_e6']:.4g}, "
                  f"{pr['removed']['fit10_hi_e6']:.4g}], residual {pr['residual']['fit10_e6']:.4g}e-6, "
                  f"share {100 * pr['share_k']:.1f} %", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=float))

    def cell(e, fw_F=None):
        s = f"{e['fit10_e6']:.3g} [{e['fit10_lo_e6']:.3g}, {e['fit10_hi_e6']:.3g}]"
        return s if fw_F is None else s + f" / {fit10(fw_F) * 1e6:.3g}"

    prots = ("sched10", "sched25", "tmr5")
    lines = ["| Network | n | k | FIT MC / FW | Removed sched 10 % | Removed sched 25 % | Removed TMR 5 PE |"
             " Removed share MC / FW (s10, s25, tmr) |", "|" + "---|" * 8]
    for net, r in rep.items():
        t = r["total"]
        row = [net, str(t["n"]), str(t["k"]), cell(t, t.get("framework_F"))]
        shares = []
        for name in prots:
            pr = r["protections"].get(name)
            if pr is None:
                row.append("")
                continue
            row.append(cell(pr["removed"], pr["removed"].get("framework_F")))
            f = pr.get("framework", {})
            fw_share = f.get("removed_F", 0.0) / t["framework_F"] if t.get("framework_F") else float("nan")
            shares.append(f"{100 * pr['share_k']:.1f} / {100 * fw_share:.1f}")
        row.append(", ".join(shares))
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "| Network | Residual s10 MC / FW / design | Residual s25 MC / FW / design | Residual TMR MC / FW / design |"
              " Protected design failures k/n (s10, s25, tmr) | CPU-h |", "|" + "---|" * 6]
    for net, r in rep.items():
        row, kn = [net], []
        for name in prots:
            pr = r["protections"].get(name)
            if pr is None:
                row.append("")
                continue
            c = cell(pr["residual"], pr["residual"].get("framework_F"))
            d = pr.get("design_residual")
            row.append(c + (f" / {d['fit10_e6']:.3g} (<= {d['fit10_hi_e6']:.3g})" if d else " / -"))
            s = pr.get("protected_stratum")
            kn.append(f"{s['k']}/{s['n']}" if s else "-")
        row += [", ".join(kn), f"{r['cpu_seconds_all'] / 3600:.0f}"]
        lines.append("| " + " | ".join(row) + " |")
    lines.append(f"\nCPU-hours of all uniform and protected shards: {sum(r['cpu_seconds_all'] for r in rep.values()) / 3600:.0f}")
    a.out.with_suffix(".md").write_text("FIT at 10 inferences per second, 1e-6, 95 % interval of the MC; "
                                        "FW = framework on the same fault space; design = failures outside the "
                                        "protected group (uniform MC) plus those of the protected design in its "
                                        "stratum (95 % upper bound)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
