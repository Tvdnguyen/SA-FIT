"""Monte Carlo replication on Verilator (W = 19): counts, CPU, and agreement with the 45.3 M upset campaign on Icarus."""
import glob
import json
import math
import sys
import numpy as np
TF, J = sys.argv[1:3]
MC = {"lenet5": ("WS", 22699983, 4477, 0.0663), "cifar_colt": ("IS", 1540004, 4142, 28.8), "resnet8": ("IS", 3049985, 4386, 9.19),
      "alexnet": ("WS", 1289997, 3513, 45.1), "traffic_sign_net": ("IS", 2999986, 3930, 2.32), "kws_cnn": ("WS", 920006, 4213, 5.67)}
agg = {}
for f in sorted(glob.glob(f"{TF}/results/mcv_{J}/*.npz")):
    z = np.load(f)
    h = json.loads(str(z["head"]))
    net = f.split("/")[-1].rsplit("_", 2)[0]
    a = agg.setdefault(net, {"n": 0, "k": 0, "seconds": 0.0, "rtl_seconds": 0.0, "chain_seconds": 0.0, "shards": 0, "changed": 0, "space": h["space_bitcycles"]})
    a["n"] += h["n"]
    a["k"] += h["failures"]
    a["seconds"] += h["seconds"]
    a["rtl_seconds"] += h["rtl_seconds"]
    a["chain_seconds"] += h["chain_seconds"]
    a["changed"] += h["changed"]
    a["shards"] += 1
for net, a in agg.items():
    df, n0, k0, fit0 = MC[net]
    p, p0 = a["k"] / a["n"], k0 / n0
    se = math.sqrt(a["k"]) / a["n"]
    se0 = math.sqrt(k0) / n0
    a.update({"p": p, "p_icarus": p0, "z": (p - p0) / math.hypot(se, se0), "ms_per_upset": 1000 * a["seconds"] / a["n"], "cpu_h": a["seconds"] / 3600,
              "rel_se": 1 / math.sqrt(max(a["k"], 1)), "fit_vlt_e6": fit0 * p / p0, "fit_icarus_e6": fit0})
    print(net, df, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in a.items()}), flush=True)
json.dump(agg, open(f"{TF}/results/mcv_summary_{J}.json", "w"), indent=1)
print("TOTAL cpu_h", sum(a["cpu_h"] for a in agg.values()), "upsets", sum(a["n"] for a in agg.values()))
