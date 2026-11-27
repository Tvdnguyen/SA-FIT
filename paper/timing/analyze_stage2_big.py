"""Stage 2 per-sample time at 16x16 and 32x32 on one speed1 core, projected as paper_timing.py does."""
import glob
import json
import sys
import numpy as np
TF, J = sys.argv[1:3]
W = np.array([8, 8, 32])
HELD = {"WS": 8, "IS": 8, "OS": 32}
out = {}
for pe in (16, 32):
    for net in ("lenet5", "alexnet"):
        for df in ("WS", "IS", "OS"):
            d = f"{TF}/results/stage2_{J}/n400_pe{pe}/{net}_{df}"
            load = lambda k: {int(json.load(open(f))["layer"]): json.load(open(f)) for f in sorted(glob.glob(f"{d}/{k}/L*_b*.json"))}
            run, gate = load("acepop8"), load("acegate8")
            s, s_ns, bits = 0.0, 0.0, 0.0
            for l in sorted(set(run) & set(gate)):
                r, g = run[l], gate[l]
                tr = (r["seconds"] - r["setup_seconds"]) / r["samples"]
                tg = (g["seconds"] - g["setup_seconds"]) / g["samples"]
                s += r["setup_seconds"] + g["setup_seconds"] + 16500 * tr + 2000 * tg
                s_ns += 16500 * tr + 2000 * tg
                z = np.load(f"{d}/acepop8/L{l:02d}_b000.npz")
                bits += 16500 * W[z["reg"]].mean() + 2000 * HELD[df]
            out[f"{net}_PE{pe}_{df}"] = {"layers": len(set(run) & set(gate)), "projected_s": s, "projected_s_no_setup": s_ns, "bits_est": bits,
                                         "ms_per_bit": 1000 * s / bits, "ms_per_bit_no_setup": 1000 * s_ns / bits}
            print(net, pe, df, json.dumps(out[f"{net}_PE{pe}_{df}"]), flush=True)
json.dump(out, open(f"{TF}/results/stage2big_{J}.json", "w"), indent=1)
