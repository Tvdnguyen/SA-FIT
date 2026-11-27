"""Selection of the dataflow at equal workload, from the acefit runs (copy of paper/analysis/dfsel.py with --pe).

FIT_SA(f) = FIT_SA * f * N_run / f_clk, with the bootstrap interval of FIT_SA scaled by the same factor.
Rule: the candidate is the dataflow with the lowest FIT_SA(f); a dataflow whose FIT_SA(f) lies inside the
95 % interval of the candidate is not separated from it, and among these the one with the fewest cycles
per inference is selected. A dataflow must also fit one inference in 1/f.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--acefit", nargs="+", required=True, help="acefit run dirs")
    ap.add_argument("--rate", type=float, default=10.0, help="inferences per second")
    ap.add_argument("--fclk", type=float, default=100e6)
    ap.add_argument("--pe", type=int, default=8, help="array size N of the acefit_*_PE<N>.json files")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nets = {}
    for d in a.acefit:
        for f in sorted(Path(d).glob(f"acefit_*_PE{a.pe}.json")):
            r = json.loads(f.read_text())
            net, df = r["map"].rsplit("_", 1)
            s = a.rate * r["n_run"] / a.fclk
            lo, hi = r["fit_abs_total_ci95"]
            crit = max(r["layers"], key=lambda l: l["fit_abs"])["layer"]
            nets.setdefault(net, {})[df] = dict(n_run=r["n_run"], fit_sa=r["fit_abs_total"], fit_f=r["fit_abs_total"] * s,
                                                lo=lo * s, hi=hi * s, feasible=r["n_run"] / a.fclk <= 1 / a.rate,
                                                critical_layer=crit, src=str(f))
    rows = ["network,dataflow,cycles,fit_sa,fit_f,fit_f_lo,fit_f_hi,feasible,lowest,tied,selected,critical_layer"]
    sel = {}
    for net, dfs in sorted(nets.items()):
        feas = {k: v for k, v in dfs.items() if v["feasible"]}
        cand = min(feas, key=lambda k: feas[k]["fit_f"])
        tied = [k for k, v in feas.items() if v["fit_f"] <= feas[cand]["hi"]]
        pick = min(tied, key=lambda k: feas[k]["n_run"])
        sel[net] = pick
        for df in ("IS", "OS", "WS"):
            v = dfs[df]
            rows.append(f"{net},{df},{v['n_run']},{v['fit_sa']:.6g},{v['fit_f']:.6g},{v['lo']:.6g},{v['hi']:.6g},"
                        f"{int(v['feasible'])},{int(df == cand)},{int(df in tied and df != cand)},{int(df == pick)},"
                        f"{v['critical_layer']}")
            print(rows[-1], flush=True)
    (out / "dfsel.csv").write_text("\n".join(rows) + "\n")
    (out / "dfsel.json").write_text(json.dumps({"rate": a.rate, "fclk": a.fclk, "selected": sel, "maps": nets}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
