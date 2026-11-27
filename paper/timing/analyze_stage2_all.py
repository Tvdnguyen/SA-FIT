"""Stage 2 per map, measured tonight at n = 400 per layer on one speed1 core, against the paper's projection."""
import csv
import glob
import json
import sys
TF, J1, J2 = sys.argv[1:4]
PT = "/speed-scratch/n_trinh2/SEULine/runs/2026-10-23/papertiming_1521331/paper_timing.csv"
paper = {(r["network"], r["dataflow"]): r for r in csv.DictReader(open(PT))}
BITS = {"lenet5": dict(IS=1503800, OS=2028824, WS=1133840), "cifar_colt": dict(IS=1485512, OS=1956920, WS=1221104),
        "traffic_sign_net": dict(IS=1502552, OS=1950056, WS=1219040), "kws_cnn": dict(IS=1536104, OS=2051048, WS=1130672),
        "resnet8": dict(IS=2781544, OS=3734344, WS=2713576), "alexnet": dict(IS=1738296, OS=2242392, WS=1439304),
        "vgg16": dict(IS=4660168, OS=5999584, WS=4030672)}
TOTAL = {"lenet5": (641, 5146.3, 19, 2366.8, 4.77e6), "cifar_colt": (7854, 11189.2, 22, 5079.1, 4.77e6), "traffic_sign_net": (2147, 8692.1, 20, 8441.2, 4.77e6),
         "kws_cnn": (1575, 5514.6, 19, 1731.0, 4.82e6), "resnet8": (4006, 30268.3, 37, 13299.0, 9.43e6), "alexnet": (6464, 13414.8, 25, 5931.1, 5.53e6),
         "vgg16": (169921, 198124.8, 117, 422709.1, 15.01e6)}
out = {}
for net in BITS:
    for df in ("WS", "IS", "OS"):
        d = f"{TF}/results/stage2_{J1}/n400/{net}_{df}" if net in ("lenet5", "alexnet") else f"{TF}/results/stage2_{J2}/n400_pe8/{net}_{df}"
        load = lambda k: {int(json.load(open(f))["layer"]): json.load(open(f)) for f in sorted(glob.glob(f"{d}/{k}/L*_b*.json"))}
        run, gate = load("acepop8"), load("acegate8")
        s, ns = 0.0, 0.0
        for l in sorted(set(run) & set(gate)):
            r, g = run[l], gate[l]
            tr = (r["seconds"] - r["setup_seconds"]) / r["samples"]
            tg = (g["seconds"] - g["setup_seconds"]) / g["samples"]
            s += r["setup_seconds"] + g["setup_seconds"] + 16500 * tr + 2000 * tg
            ns += 16500 * tr + 2000 * tg
        p = float(paper[(net, df)]["stage2_cpu_s"])
        out[f"{net}_{df}"] = {"layers": len(set(run) & set(gate)), "s": s, "s_no_setup": ns, "paper_s": p, "ratio": s / p, "bits": BITS[net][df],
                              "ms_per_bit": 1000 * s / BITS[net][df], "ms_per_bit_no_setup": 1000 * ns / BITS[net][df], "paper_ms_per_bit": 1000 * p / BITS[net][df]}
        print(net, df, json.dumps({k: round(v, 3) for k, v in out[f"{net}_{df}"].items()}), flush=True)
json.dump(out, open(f"{TF}/results/stage2all.json", "w"), indent=1)
tot_new = sum(v["s"] for v in out.values())
tot_paper = sum(v["paper_s"] for v in out.values())
print("TOTAL stage2 tonight", tot_new, "paper", tot_paper, "ratio", tot_new / tot_paper)
