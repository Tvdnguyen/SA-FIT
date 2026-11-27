"""Same upsets on the same core: Stage 2 against RTL injection under Verilator, projected to the production sample.

Each task replayed the n = 400 run8 and gate8 samples of one layer on the RTL and then ran Stage 2 on the same draws,
sequentially on one core. Both sides scale the same way: 16,500 run samples and 2,000 gate samples per layer.
"""
import csv
import glob
import json
import os
import sys

SW = "/speed-scratch/n_trinh2/timing_same_2026-11-06/results/" + sys.argv[1]
PT = "/speed-scratch/n_trinh2/SEULine/runs/2026-10-23/papertiming_1521331/paper_timing.csv"
NETS = ["lenet5", "cifar_colt", "traffic_sign_net", "kws_cnn", "resnet8", "alexnet", "vgg16"]
LAYERS = dict(lenet5=5, cifar_colt=5, traffic_sign_net=5, kws_cnn=5, resnet8=10, alexnet=6, vgg16=16)
DFS = ["WS", "IS", "OS"]
NRUN, NGATE = 16500, 2000
MIN32 = 32 * 60

paper = {(r["network"], r["dataflow"]): float(r["stage1_cpu_s"]) for r in csv.DictReader(open(PT))}
tonight = json.load(open("/speed-scratch/n_trinh2/timing_frame_2026-11-06/results/stage2all.json"))


def steps(d):
    return d["s_prep"] + d["s_run"] + d["s_post"] + d["s_resume"]


rows, missing = [], []
for net in NETS:
    for df in DFS:
        tot = dict(net=net, df=df, stage1=paper[(net, df)], s2=0.0, s2_setup=0.0, rtl=0.0, rtl_pass=0.0, rtl_resume=0.0,
                   rtl_sim=0.0, bits=0.0, changed=0.0, mismatch=0, compared=0, fail_rtl=0, fail_stage2=0)
        fwd_s, fwd_n, n_images, layers = 0.0, 0, 0, {}
        for l in range(LAYERS[net]):
            fr = f"{SW}/rtl/{net}_{df}_L{l:02d}.json"
            s2r = f"{SW}/stage2/{net}_{df}/acepop8/L{l:02d}_b000.json"
            s2g = f"{SW}/stage2/{net}_{df}/acegate8/L{l:02d}_b000.json"
            if not all(os.path.exists(f) for f in (fr, s2r, s2g)):
                missing.append(f"{net} {df} L{l}")
                continue
            j, r, g = json.load(open(fr)), json.load(open(s2r)), json.load(open(s2g))
            tr = (r["seconds"] - r["setup_seconds"]) / r["samples"]
            tg = (g["seconds"] - g["setup_seconds"]) / g["samples"]
            s2 = 16500 * tr + 2000 * tg
            setup = r["setup_seconds"] + g["setup_seconds"]
            scale = {"run": NRUN, "gate": NGATE}
            rtl_l = sum(steps(j[k]) / j[k]["samples"] * scale[k] for k in scale)
            tot["s2"] += s2 + setup
            tot["s2_setup"] += setup
            tot["rtl"] += rtl_l
            for k in scale:
                d, f = j[k], scale[k] / j[k]["samples"]
                tot["rtl_pass"] += f * (d["s_prep"] + d["s_run"] + d["s_post"])
                tot["rtl_resume"] += f * d["s_resume"]
                tot["rtl_sim"] += f * d["s_sim"]
                tot["bits"] += f * d["bits"]
                tot["changed"] += f * d["changed"]
                tot["mismatch"] += d["mismatch"]
                tot["compared"] += d["bits"]
                tot["fail_rtl"] += d["fail_rtl"]
                tot["fail_stage2"] += d["fail_stage2"]
                fwd_s += d["s_forward"]
                fwd_n += d["n_forward"]
            n_images = j["n_images"]
            layers[l] = dict(s2=s2 + setup, rtl=rtl_l)
        # the clean run of an image is shared by every upset on it, so the campaign pays it once per pool image
        tot["rtl_forward"] = n_images * fwd_s / max(fwd_n, 1)
        tot["rtl"] += tot["rtl_forward"]
        tot["rtl_core"] = tot["rtl_sim"] + tot["rtl_resume"] + tot["rtl_forward"]
        tot["ms_forward"] = 1000 * fwd_s / max(fwd_n, 1)
        tot["s2_tonight"] = tonight[f"{net}_{df}"]["s"]
        tot["layers"] = layers
        rows.append(tot)

json.dump(rows, open(f"{SW}/same_workload.json", "w"), indent=1)
print("missing", missing)
hdr = f"{'config':24s} {'Mbits':>6s} {'chg':>5s} {'S1':>8s} {'S2':>9s} {'S2old':>9s} {'RTL':>9s} {'pass':>8s} {'resume':>9s} {'fwd':>6s} {'S2/RTL':>6s} {'(S1+S2)/RTL':>11s} {'mismatch':>12s} {'failrtl/s2':>11s}"
print(hdr)
for t in rows:
    print(f"{t['net'] + '_' + t['df']:24s} {t['bits'] / 1e6:6.2f} {t['changed'] / max(t['bits'], 1):5.2f} {t['stage1']:8.0f} {t['s2']:9.0f} {t['s2_tonight']:9.0f} {t['rtl']:9.0f} {t['rtl_pass']:8.0f} {t['rtl_resume']:9.0f} {t['rtl_forward']:6.0f} {t['s2'] / t['rtl']:6.2f} {(t['stage1'] + t['s2']) / t['rtl']:11.2f} {t['mismatch']:5d}/{t['compared']:<7d} {t['fail_rtl']:5d}/{t['fail_stage2']:<5d}")


def group(name, sel):
    S = [t for t in rows if sel(t)]
    s1, s2, r, b, rc = (sum(t[k] for t in S) for k in ("stage1", "s2", "rtl", "bits", "rtl_core"))
    print(f"{name:16s} bits {b / 1e6:7.2f} M | min on 32 cores: S1 {s1 / MIN32:7.1f} S2 {s2 / MIN32:7.1f} S1+S2 {(s1 + s2) / MIN32:7.1f} RTL {r / MIN32:7.1f} RTL no text i/o {rc / MIN32:7.1f} | ms/bit S2 {1000 * s2 / b:6.2f} RTL {1000 * r / b:6.2f} | S2/RTL {s2 / r:.2f} (S1+S2)/RTL {(s1 + s2) / r:.2f}")


print("== per dataflow, seven networks")
for df in DFS:
    group(df, lambda t: t["df"] == df)
print("== per network, three dataflows")
for net in NETS:
    group(net, lambda t: t["net"] == net)
print("== per network and dataflow without VGG-16")
for df in DFS:
    group(df + " no VGG", lambda t: t["df"] == df and t["net"] != "vgg16")
group("ALL", lambda t: True)
group("ALL no VGG", lambda t: t["net"] != "vgg16")
print("total mismatch", sum(t["mismatch"] for t in rows), "of", sum(t["compared"] for t in rows))
print("== VGG-16 by layer (min on 32 cores, three dataflows)")
for l in range(16):
    a = sum(t["layers"].get(l, {}).get("s2", 0) for t in rows if t["net"] == "vgg16") / MIN32
    b = sum(t["layers"].get(l, {}).get("rtl", 0) for t in rows if t["net"] == "vgg16") / MIN32
    print(f"L{l:02d} S2 {a:7.2f} RTL {b:7.2f}")
