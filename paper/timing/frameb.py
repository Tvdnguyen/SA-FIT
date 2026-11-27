"""CPU time to the same deliverable on one Xeon Gold 6130 core: whole-network F, F of every layer, F of every PE.

Framework: the measured Stage 2 CPU time of the configuration, scaled by (relative standard error / target)^2, the
standard errors being the bootstrap ones of fw_space (16,500 register-cycles per layer, W = 19 bits).
Uniform injector at t seconds per upset: n = (1 - p) / (p r^2) independent upsets per stratum, p from the 45.3 M upset
Monte Carlo for the whole network and F_s / S_s for a stratum, which is generous to the injector (no clustering, no
draw wasted on a dead stratum).
"""
import glob
import json
import statistics
import sys

TF, RTLJ, VLTJ, ENFJ = sys.argv[1:5]
FW = "/speed-scratch/n_trinh2/Framework_thesis/runs/2026-10-30/mc_fw_space_1553044"
PT = "/speed-scratch/n_trinh2/SEULine/runs/2026-10-23/papertiming_1521331/paper_timing.json"
MC = {"lenet5": ("WS", 22699983, 4477), "cifar_colt": ("IS", 1540004, 4142), "resnet8": ("IS", 3049985, 4386),
      "alexnet": ("WS", 1289997, 3513), "vgg16": ("IS", 12300016, 2945), "traffic_sign_net": ("IS", 2999986, 3930),
      "kws_cnn": ("WS", 920006, 4213)}
SIZING = {"lenet5": 2366.8, "cifar_colt": 5079.1, "traffic_sign_net": 8441.2, "kws_cnn": 1731.0, "resnet8": 13299.0,
          "alexnet": 5931.1, "vgg16": 422709.1}
BITS = 8 + 8 + 19
pt = {(r["network"], r["dataflow"]): r for r in json.load(open(PT))["rows"]}
spaces = json.load(open(f"{TF}/results/spaces.json"))
rtl = json.load(open(f"{TF}/results/rtl_summary_{RTLJ}.json"))
vlt = json.load(open(f"{TF}/results/rtl_summary_{VLTJ}.json")) if VLTJ != "0" else {}
enf = {}
for f in glob.glob(f"{TF}/results/enfor_ours/*_th1_bs1_{ENFJ}.json"):
    j = json.load(open(f))
    if j["bsize"] == 1:
        enf.setdefault(j["net"], []).append(j["cpu_ms_per_fault_input"] / 1000)
enf = {k: sum(v) / len(v) for k, v in enf.items()}
print("enfor independent-upset s", enf)
import os
S2ALL = json.load(open(f"{TF}/results/stage2all.json")) if os.path.exists(f"{TF}/results/stage2all.json") else {}
MCV = json.load(open(f"{TF}/results/mcv_summary_{sys.argv[5]}.json")) if len(sys.argv) > 5 and os.path.exists(f"{TF}/results/mcv_summary_{sys.argv[5]}.json") else {}
res = {}
for net, (df, n, k) in MC.items():
    p = k / n
    j = json.load(open(f"{FW}/fw_space_{net}_{df}.json"))["without_load"]
    F, se = j["F_total"], j["F_total_boot_se"]
    rse = se / F
    r0 = pt[(net, df)]
    S2, S1 = r0["stage2_cpu_s"], r0["stage1_cpu_s"]
    tonight = S2ALL.get(f"{net}_{df}", {}).get("ratio", 1.0)
    S2 *= tonight
    fixed = S1 + SIZING[net] / 3
    lay = {int(a): b["projected_s"] * tonight for a, b in r0["stage2_layers"].items()}
    sp = spaces[f"{net}_{df}"]
    Sl = [e * 64 * BITS for e in sp["edges_per_layer"]]
    Fl, sl = j["F_layer"], j["F_layer_boot_se"]
    live = [i for i in range(len(Fl)) if Fl[i] > 0]
    t = {"icarus": rtl[f"{net}_{df}"]["seconds"] / rtl[f"{net}_{df}"]["n"]}
    if f"{net}_{df}" in vlt:
        t["verilator"] = vlt[f"{net}_{df}"]["seconds"] / vlt[f"{net}_{df}"]["n"]
    if net in MCV:
        t["verilator"] = MCV[net]["seconds"] / MCV[net]["n"]
    if net in enf:
        t["enfor_bs1"] = enf[net]
    def fw_d1(r):
        return S2 * (rse / r) ** 2
    def fw_d2(r):
        return sum(lay[i] * (sl[i] / Fl[i] / r) ** 2 for i in live)
    Fp, sp_ = j["F_pe"], j["F_pe_boot_se"]
    rpe = [s / f for f, s in zip(Fp, sp_) if f > 0]
    med_rpe, med_F = statistics.median(rpe), statistics.median([f for f in Fp if f > 0])
    def fw_d3(r):
        return S2 * (med_rpe / r) ** 2
    def inj_d1(tt, r):
        return tt * (1 - p) / (p * r * r)
    def inj_d2(tt, r):
        return tt * sum((1 - Fl[i] / Sl[i]) / (Fl[i] / Sl[i]) / (r * r) for i in live)
    def inj_d3(tt, r):
        return tt * sum(Sl) / (med_F * r * r)
    match_layer = sum((Sl[i] / Fl[i] - 1) / (sl[i] / Fl[i]) ** 2 for i in live)
    live_pe = [i for i in range(len(Fp)) if Fp[i] > 0 and sp_[i] > 0]
    match_pe = sum((sum(Sl) / 64 / Fp[i] - 1) / (sp_[i] / Fp[i]) ** 2 for i in live_pe)
    match_tot = (1 - p) / p / rse ** 2
    row = {"net": net, "df": df, "upsets_to_match": {"whole": match_tot, "each_layer": match_layer, "each_pe": match_pe},
           "match_cpu_h": {a: {"whole": b * match_tot / 3600, "each_layer": b * match_layer / 3600, "each_pe": b * match_pe / 3600} for a, b in t.items()},
           "fw_as_run_cpu_h": {"stage2": S2 / 3600, "stage1": S1 / 3600, "sizing_third": SIZING[net] / 3 / 3600}, "p_mc": p, "F": F, "rse16500": rse, "layer_rse": {i: sl[i] / Fl[i] for i in live}, "layers_dead": [i for i in range(len(Fl)) if Fl[i] <= 0],
           "median_pe_rse": med_rpe, "S2_s": S2, "S1_s": S1, "sizing_third_s": SIZING[net] / 3, "t_s": t,
           "D1_r1.5pct": {"fw": fw_d1(0.015), **{a: inj_d1(b, 0.015) for a, b in t.items()}},
           "D2_r5pct": {"fw": fw_d2(0.05), **{a: inj_d2(b, 0.05) for a, b in t.items()}},
           "D3_r10pct": {"fw": fw_d3(0.10), **{a: inj_d3(b, 0.10) for a, b in t.items()}}}
    res[net] = row
    print(net, df, f"p={p:.3e} rse={rse:.4f} S2={S2:.0f} S1={S1:.0f}")
    print("    t_ms", {a: round(1000 * b, 3) for a, b in t.items()}, "layer_rse", {i: round(v, 3) for i, v in row["layer_rse"].items()}, "median_pe_rse", round(med_rpe, 3))
    print("    match paper precision, upsets", {a: f"{b:.3g}" for a, b in row["upsets_to_match"].items()}, "CPU-h", {a: {x: round(y, 2) for x, y in b.items()} for a, b in row["match_cpu_h"].items()}, "fw as run CPU-h", {a: round(b, 2) for a, b in row["fw_as_run_cpu_h"].items()})
    for d in ("D1_r1.5pct", "D2_r5pct", "D3_r10pct"):
        print("   ", d, {a: round(b / 3600, 2) for a, b in row[d].items()}, "CPU-h; fixed cost of the framework", round(fixed / 3600, 2), "CPU-h")
json.dump(res, open(f"{TF}/results/frameb.json", "w"), indent=1)
