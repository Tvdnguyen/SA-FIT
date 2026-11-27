"""Paper-table CSVs per array size (tab_dfsel, tab_sched_sel, tab_pe_sel, tab_time) and an 8/16/32 comparison.

Inputs are the outputs of the paper tools, unchanged:
  --dfsel   N:<dir with dfsel.json of dfsel_pe.py --pe N>   (one per array size)
  --acefit  acefit run dirs (acefit_<map>_PE<N>.json, schedule/acebudget_<map>_PE<N>.csv)
  --pefit   pe_fit.py output dirs (pefit_<map>_PE<N>.json)
  --timing  N:<paper_timing.csv>   (optional, one per array size)
The schedule and the critical set are read on the dataflow selected at that array size, as in the paper.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

NETS = [("lenet5", "LeNet-5"), ("cifar_colt", "COLT"), ("resnet8", "ResNet-8"), ("alexnet", "AlexNet"),
        ("vgg16", "VGG-16"), ("traffic_sign_net", "Traffic-sign CNN"), ("kws_cnn", "Keyword-spotting CNN")]
DFS = ("IS", "OS", "WS")


def write(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def layers_cell(r: dict) -> str:
    l1 = [int(x) for x in r["level1_layers"].split() if x]
    l2 = [int(x) for x in r["level2_layers"].split() if x]
    parts = sorted([(x, 1) for x in l1] + [(x, 2) for x in l2])
    return " ".join(f"{x}^{lv}" for x, lv in parts) or "none"


def hms(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dfsel", nargs="+", required=True)
    ap.add_argument("--acefit", nargs="+", required=True)
    ap.add_argument("--pefit", nargs="+", required=True)
    ap.add_argument("--timing", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sel, dfj = {}, {}
    for s in a.dfsel:
        n, d = s.split(":", 1)
        j = json.loads((Path(d) / "dfsel.json").read_text())
        sel[int(n)], dfj[int(n)] = j["selected"], j["maps"]
    ace, sched = {}, {}
    for d in a.acefit:
        for f in Path(d).glob("acefit_*_PE*.json"):
            r = json.loads(f.read_text())
            ace[(r["map"], int(r["pe"]))] = r
        for f in (Path(d) / "schedule").glob("acebudget_*_PE*.csv"):
            rows = list(csv.DictReader(f.open()))
            if rows:
                sched[(rows[0]["map"], int(rows[0]["pe"]))] = rows
    pef = {}
    for d in a.pefit:
        for f in Path(d).glob("pefit_*_PE*.json"):
            r = json.loads(f.read_text())
            pef[(r["map"], int(r["pe"]))] = r
    tim = {}
    for s in a.timing:
        n, f = s.split(":", 1)
        for r in csv.DictReader(open(f)):
            tim.setdefault(int(n), {}).setdefault(r["network"], {})[r["dataflow"]] = (
                float(r["stage1_cpu_s"] or "nan"), float(r["stage2_cpu_s"]))

    cmp_rows = []
    for N in sorted(sel):
        maps = dfj[N]
        t_df, t_sc, t_pe, t_tm = [], [], [], []
        for net, name in NETS:
            if net not in maps:
                continue
            m = maps[net]
            pick = sel[N][net]
            fits = {df: m[df]["fit_f"] for df in DFS}
            low = min(fits, key=fits.get)
            mark = {df: ("*" if df == low else "+" if m[df]["fit_f"] <= m[low]["hi"] else "") for df in DFS}
            a_sel = ace[(f"{net}_{pick}", N)]
            crit = m[pick]["critical_layer"]
            ctype = "fc" if a_sel["layers"][crit]["gemm_M"] == 1 else "conv"
            t_df.append([name] + [f"{m[df]['n_run'] / 1e3:.1f}" for df in DFS]
                        + [f"{m[df]['fit_f'] / 1e-6:.3g}{mark[df]}" for df in DFS]
                        + [pick, f"{m[pick]['fit_sa'] / 1e-4:.2f}", f"{crit} ({ctype})"])
            rows = sched.get((f"{net}_{pick}", N))
            cells = []
            for b in (10, 25):
                r = next((r for r in rows or [] if r["policy"] == "framework" and int(float(r["budget_pct"])) == b), None)
                cells += (["none"] * 3 if r is None else
                          [layers_cell(r), f"{float(r['added_cycles_pct']):.1f}", f"{100 * float(r['removal']):.1f}"])
            t_sc.append([f"{name} ({pick})"] + cells)
            p = pef.get((f"{net}_{pick}", N))
            if p is not None:
                arr, cf = p["array_fit_abs"], p["critical_fit_abs"]
                t_pe.append([f"{name} ({pick})", " ".join(f"({r},{c})" for r, c in p["critical_pes"]),
                             f"{cf / 1e-4:.2f}", f"{arr / 1e-4:.2f}", f"{(arr - cf) / 1e-4:.2f}",
                             f"{p['split_half_overlap_mean']:.1f}"])
            if N in tim and net in tim[N]:
                s1 = sum(v[0] for v in tim[N][net].values())
                s2 = sum(v[1] for v in tim[N][net].values())
                t_tm.append([name, hms(s1 / 32), hms(s2 / 32), hms((s1 + s2) / 32), f"{(s1 + s2) / 3600:.1f}"])
            for df in DFS:
                r = ace[(f"{net}_{df}", N)]
                R = N
                n_ace = sum(l["n_ace"] + l.get("n_gate", 0) for l in r["layers"])
                ace_frac = n_ace / (3 * R * R * r["n_run"])
                p = pef.get((f"{net}_{df}", N))
                if p is None:
                    continue
                v = np.array(p["pe_fit_abs"])
                tot = v.sum()
                row0 = v[0].sum() / tot if tot else 0.0
                col_share = v.sum(0) / tot if tot else v.sum(0)
                crit_rows = [rc[0] for rc in p["critical_pes"]]
                rows_used = max(min(l["gemm_M"], R) for l in r["layers"])
                cmp_rows.append([net, N, df, int(df == pick), r["n_run"], f"{r['fit_abs_total'] / 1e-4:.4g}",
                                 f"{m[df]['fit_f'] / 1e-6:.4g}", f"{ace_frac:.4f}", f"{row0:.4f}",
                                 f"{1 / R:.4f}", sum(1 for x in crit_rows if x == 0),
                                 f"{p['critical_share']:.4f}", f"{p['share_by_k']['5']:.4f}",
                                 f"{p['gini']:.3f}", f"{p['max_over_mean']:.2f}", p["n_pe_zero"],
                                 f"{p['split_half_overlap_mean']:.2f}", f"{float(np.max(col_share)) * R:.2f}",
                                 " ".join(f"({x};{y})" for x, y in p["critical_pes"]),
                                 m[df]["critical_layer"], rows_used])
        write(out / f"tab_dfsel_PE{N}.csv",
              ["network", "cycles_k_IS", "cycles_k_OS", "cycles_k_WS", "fit10_e-6_IS", "fit10_e-6_OS", "fit10_e-6_WS",
               "selected", "fit_sa_e-4", "critical_layer"], t_df)
        write(out / f"tab_sched_sel_PE{N}.csv",
              ["network_df", "b10_layers", "b10_added_pct", "b10_removed_pct", "b25_layers", "b25_added_pct",
               "b25_removed_pct"], t_sc)
        write(out / f"tab_pe_sel_PE{N}.csv",
              ["network_df", "critical_pes_row_col", "set_fit_e-4", "array_fit_e-4", "after_tmr_e-4", "stable_of_5"], t_pe)
        if t_tm:
            write(out / f"tab_time_PE{N}.csv", ["network", "stage1_32cores", "stage2_32cores", "total_32cores", "cpu_h"], t_tm)
    write(out / "compare_8_16_32.csv",
          ["network", "pe", "dataflow", "selected", "n_run", "fit_sa_e-4", "fit10_e-6", "ace_fraction", "row0_fit_share",
           "row0_uniform_share", "critical_in_row0", "top5_share", "top5_share_check", "gini", "max_over_mean",
           "n_pe_zero", "split_half_overlap", "max_col_share_x_R", "critical_pes", "critical_layer", "max_rows_used"],
          cmp_rows)
    print(f"{len(ace)} acefit maps, {len(pef)} pefit maps, {len(sched)} schedules, sizes {sorted(sel)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
