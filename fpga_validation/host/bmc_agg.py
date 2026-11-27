"""Board strata (fv_sfi.py uniform, fv_bmc.py group / sched / tmr / pair) into the FIT that each protection
removes and leaves, against the framework on the same fault space.

For a protection with group G (the layers of the schedule, or the flip-flops of the hardened PEs) of S_G
bit-cycles in the injector's space S of one inference:
  removed    the failures in G that the protection removes, X (every failure of a level-1 layer and of a
             hardened PE; the failures of a level-2 layer outside its weight registers, which stay, as
             the framework counts them). The uniform rows that fall in G and the rows of the group stratum
             are one uniform sample of G: F_X = (k_X / n_G) S_G, Clopper-Pearson at 95 %.
  residual   F - F_X: the failures outside G from the uniform rows, (k_out / n) S, plus the failures of G
             outside X.
  protected  the protected design: the failures outside G plus those of the protected stratum (sched or
             tmr), (k_P / n_P) S_P, whose space holds both runs of a level-1 layer or the three copies.
  pair       the failing upsets of G re-run on the protected design: how many still fail.
FIT at 10 inferences per second and 100 MHz, in 1e-6: FIT_bit f / f_clk F = 9.09e-12 F (x 1e6).

python bmc_agg.py --board <dir with sfi_*.json and bmc/> --sets bmc_sets.txt --fw fw_space_summary.csv \
       [--rtl <dir of fv_bmc tb replicas>] --out bmc.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from fv_sfi import clopper_pearson

FIT10_E6 = 9.09e-5 * 10.0 / 1e8 * 1e6


def parse_sched(s):
    return {int(a): int(b) for a, b in (t.split(":") for t in s.split(",") if t)}


def parse_pes(s, pe=8):
    return {int(r) * pe + int(c) for r, c in (t.split(",") for t in s.split(";") if t)}


def binom(k, n, S):
    lo, hi = clopper_pearson(k, n) if n else (0.0, 1.0)
    return {"k": k, "n": n, "S": S, "F": k / n * S if n else 0.0, "F_lo": lo * S, "F_hi": hi * S}


def fit(e):
    return {key: e[q] * FIT10_E6 for key, q in (("fit", "F"), ("lo", "F_lo"), ("hi", "F_hi"))}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True, type=Path)
    ap.add_argument("--sets", required=True, type=Path)
    ap.add_argument("--fw", required=True, type=Path)
    ap.add_argument("--rtl", type=Path, default=None)
    ap.add_argument("--sizes", type=Path, default=Path("."), help="fv_bmc.py group outputs that give S_G")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    fw = {r["network"]: r for r in csv.DictReader(a.fw.open())}
    rep, lines = {}, []
    for line in a.sets.read_text().splitlines():
        if not line.strip():
            continue
        net, df, s10, s25, hs = line.split()[:5]
        U = load(a.board / f"sfi_{net}_{df}_acc19_all.json")
        if U is None:
            continue
        S, rows = int(U["summary"]["space_bitcycles"]), U["rows"]
        n, k = len(rows), sum(r["fail"] for r in rows)
        r_net = {"df": df, "uniform": binom(k, n, S), "protections": {}}
        r_net["uniform"].update(fit(r_net["uniform"]))
        f = fw.get(net, {})
        r_net["uniform"]["framework_fit"] = float(f["FIT10_e-6"]) if f else None
        for name, arg in (("sched10", s10), ("sched25", s25), ("tmr5", hs)):
            if name.startswith("sched"):
                lv = parse_sched(arg)
                inG = lambda r: r["layer"] in lv
                inX = lambda r: r["layer"] in lv and not (lv[r["layer"]] == 2 and r["reg"] == 1)
            else:
                P = parse_pes(arg)
                inG = lambda r: r["r"] * 8 + r["c"] in P
                inX = inG
            G = load(a.board / "bmc" / f"{net}_{name}_group.json")
            Pr = load(a.board / "bmc" / f"{net}_{name}_prot.json")
            Pa = load(a.board / "bmc" / f"{net}_{name}_pair.json")
            uG = [r for r in rows if inG(r)]
            gr = G["rows"] if G else []
            nG = len(uG) + len(gr)
            if G:
                S_G = G["space_bitcycles"]
            else:
                # no group stratum: the uniform rows in G are the sample of G, and the size of G comes from a
                # fv_bmc.py group output of the same group (any backend, any n: only its space is read)
                tr = str.maketrans(":;,", "___")
                Z = load(a.sizes / f"{net}_group_{arg.translate(tr)}.json")
                if Z is None:
                    raise SystemExit(f"{net} {name}: no group stratum and no size file")
                S_G = Z["space_bitcycles"]
            kX = sum(r["fail"] for r in uG if inX(r)) + sum(r["fail"] for r in gr if inX(r))
            kGX = sum(r["fail"] for r in uG if not inX(r)) + sum(r["fail"] for r in gr if not inX(r))
            uout = [r for r in rows if not inG(r)]
            out = binom(sum(r["fail"] for r in uout), n, S)
            rem = binom(kX, nG, S_G)
            gx = binom(kGX, nG, S_G)
            res = {"F": out["F"] + gx["F"], "F_lo": out["F_lo"] + gx["F_lo"], "F_hi": out["F_hi"] + gx["F_hi"]}
            pr = {"group_samples": nG, "group_space": S_G, "uniform_in_group": len(uG),
                  "removed": dict(rem, **fit(rem)), "residual": dict(res, **fit(res)), "outside": out}
            if Pr:
                st = binom(Pr["failures"], Pr["samples"], Pr["space_bitcycles"])
                des = {"F": out["F"] + st["F"], "F_lo": out["F_lo"] + st["F_lo"], "F_hi": out["F_hi"] + st["F_hi"]}
                pr["protected_stratum"] = dict(st, changed=Pr["changed"],
                                               mismatches=sum(r.get("mismatch", 0) for r in Pr["rows"]))
                pr["protected_design"] = dict(des, **fit(des))
            if Pa:
                pr["pair"] = {"reruns": Pa["samples"], "still_fail": Pa["failures"], "changed": Pa["changed"],
                              "still_fail_weight_level2": sum(r["fail"] for r in Pa["rows"] if not inX(r))}
            if f:
                pr["framework"] = {"removed_fit": float(f[f"{name}_F_removed" if name != "tmr5" else "tmr_F_removed"]) * FIT10_E6,
                                   "residual_fit": float(f[f"{name}_FIT10_residual_e-6" if name != "tmr5" else "tmr_FIT10_residual_e-6"])}
                pr["framework"]["removed_inside"] = rem["F_lo"] * FIT10_E6 <= pr["framework"]["removed_fit"] <= rem["F_hi"] * FIT10_E6
                pr["framework"]["residual_inside"] = res["F_lo"] * FIT10_E6 <= pr["framework"]["residual_fit"] <= res["F_hi"] * FIT10_E6
            if a.rtl:
                agree = {}
                for part, B in (("group", G), ("prot", Pr)):
                    R = load(a.rtl / f"{net}_{name}_{part}.json")
                    if B and R:
                        rb = {r["i"]: r["fail"] for r in B["rows"]}
                        rr = {r["i"]: r["fail"] for r in R["rows"]}
                        common = set(rb) & set(rr)
                        agree[part] = {"rows": len(common), "disagree": sum(rb[i] != rr[i] for i in common)}
                pr["rtl_agreement"] = agree
            r_net["protections"][name] = pr
            fwr = pr.get("framework", {})
            lines.append(f"| {net} ({df}) | {name} | {rem['k']}/{nG} | {pr['removed']['fit']:.3g} [{pr['removed']['lo']:.3g}, "
                         f"{pr['removed']['hi']:.3g}] | {fwr.get('removed_fit', float('nan')):.3g} | "
                         f"{pr['residual']['fit']:.3g} [{pr['residual']['lo']:.3g}, {pr['residual']['hi']:.3g}] | "
                         f"{fwr.get('residual_fit', float('nan')):.3g} | "
                         f"{pr.get('protected_stratum', {}).get('k', '-')}/{pr.get('protected_stratum', {}).get('n', '-')} | "
                         f"{pr.get('pair', {}).get('still_fail', '-')}/{pr.get('pair', {}).get('reruns', '-')} |")
        rep[net] = r_net
    a.out.write_text(json.dumps(rep, indent=1))
    head = ("| Network | Protection | k_X/n_G | Removed FIT board [95 %] | Removed FIT framework | Residual FIT board [95 %] "
            "| Residual FIT framework | Protected stratum k/n | Pair still failing |\n|" + "---|" * 9)
    a.out.with_suffix(".md").write_text(head + "\n" + "\n".join(lines) + "\n")
    print(head)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
