"""Stage 2 in the frame: per-sample time, projection against measured n = 16,500, per-layer F and its standard error."""
import csv
import glob
import json
import os
import sys
import numpy as np
TF = sys.argv[1]
J400, J16500 = sys.argv[2], sys.argv[3]
R = f"{TF}/results"
PT = "/speed-scratch/n_trinh2/SEULine/runs/2026-10-23/papertiming_1521331/paper_timing"
paper = {(r["network"], r["dataflow"]): float(r["stage2_cpu_s"]) for r in csv.DictReader(open(PT + ".csv"))}
BITS = {("lenet5", "IS"): 1503800, ("lenet5", "OS"): 2028824, ("lenet5", "WS"): 1133840,
        ("alexnet", "IS"): 1738296, ("alexnet", "OS"): 2242392, ("alexnet", "WS"): 1439304}
out = {"per_map": {}}


def load(d):
    return {int(json.load(open(f))["layer"]): json.load(open(f)) for f in sorted(glob.glob(d + "/L*_b*.json"))}


for net in ("lenet5", "alexnet"):
    for df in ("OS", "WS", "IS"):
        d = f"{R}/stage2_{J400}/n400/{net}_{df}"
        run, gate = load(d + "/acepop8"), load(d + "/acegate8")
        proj, rows = 0.0, {}
        for l in sorted(set(run) & set(gate)):
            r, g = run[l], gate[l]
            tr = (r["seconds"] - r["setup_seconds"]) / r["samples"]
            tg = (g["seconds"] - g["setup_seconds"]) / g["samples"]
            s = 16500 * tr + 2000 * tg
            proj += s + r["setup_seconds"] + g["setup_seconds"]
            rows[l] = {"t_run_ms": 1000 * tr, "t_gate_ms": 1000 * tg, "no_setup_s": s}
        no_setup = sum(v["no_setup_s"] for v in rows.values())
        out["per_map"][f"{net}_{df}"] = {"layers": rows, "projected_s_with_setup": proj, "projected_s_no_setup": no_setup,
                                         "paper_stage2_s": paper[(net, df)], "ratio_to_paper": proj / paper[(net, df)],
                                         "ms_per_bit_with_setup": 1000 * proj / BITS[(net, df)],
                                         "ms_per_bit_no_setup": 1000 * no_setup / BITS[(net, df)]}
        print(net, df, json.dumps({k: v for k, v in out["per_map"][f"{net}_{df}"].items() if k != "layers"}), flush=True)

WIDTH = np.array([8, 8, 32])
HELD = {"WS": 1, "IS": 0, "OS": 2}


def pc(x):
    x = np.asarray(x, np.uint64)
    c = np.zeros(x.shape, np.int64)
    for b in range(32):
        c += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    return c


for net in ("lenet5", "alexnet"):
    d = f"{R}/stage2_{J16500}/n16500/{net}_OS"
    run, gate = load(d + "/acepop8"), load(d + "/acegate8")
    tot_m, F, V, layers = 0.0, 0.0, 0.0, {}
    for l in sorted(run):
        r, g = run[l], gate[l]
        tr = (r["seconds"] - r["setup_seconds"]) / r["samples"]
        tg = (g["seconds"] - g["setup_seconds"]) / g["samples"]
        measured_prod = r["seconds"] + g["setup_seconds"] + 2000 * tg
        tot_m += measured_prod
        z = np.load(f"{d}/acepop8/L{l:02d}_b000.npz")
        reg, kap = z["reg"], pc(z["fail_exact"])
        N = z["n_ace_per_register"].astype(float)
        Fl, Vl, per = 0.0, 0.0, {}
        for i in range(3):
            m = reg == i
            if m.sum() == 0:
                continue
            Fs = N[i] * kap[m].mean()
            Vs = N[i] ** 2 * kap[m].var(ddof=1) / m.sum()
            Fl += Fs
            Vl += Vs
            per[int(i)] = {"F": Fs, "n": int(m.sum()), "N": N[i], "failing_samples": int((kap[m] > 0).sum())}
        zg = np.load(f"{d}/acegate8/L{l:02d}_b000.npz")
        kg = pc(zg["fail_exact"])
        Ng = float(zg["n_gate"])
        Fg, Vg = Ng * kg.mean(), Ng ** 2 * kg.var(ddof=1) / kg.size
        layers[l] = {"F": Fl + Fg, "se": float(np.sqrt(Vl + Vg)), "t_run_ms": 1000 * tr, "t_gate_ms": 1000 * tg,
                     "production_s": measured_prod, "per_reg": per, "F_gate": Fg, "seconds_run": r["seconds"], "setup_run": r["setup_seconds"]}
        F += Fl + Fg
        V += Vl + Vg
    out[f"{net}_OS_n16500"] = {"measured_production_s": tot_m, "F": F, "se": float(np.sqrt(V)), "rel_se": float(np.sqrt(V) / F), "layers": layers,
                               "ratio_to_projection_n400": tot_m / out["per_map"][f"{net}_OS"]["projected_s_with_setup"],
                               "ratio_to_paper": tot_m / paper[(net, "OS")], "ms_per_bit": 1000 * tot_m / BITS[(net, "OS")]}
    print(net, "OS n16500", json.dumps(out[f"{net}_OS_n16500"]), flush=True)
json.dump(out, open(f"{R}/stage2_summary.json", "w"), indent=1)
