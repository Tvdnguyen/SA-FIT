"""Same seed, same upsets: do Icarus and Verilator give the same verdict on every upset?"""
import glob
import json
import os
import sys
import numpy as np
TF, A, B = sys.argv[1:4]
tot = {"nets": 0, "upsets": 0, "changed_diff": 0, "fail_diff": 0}
for f in sorted(glob.glob(f"{TF}/results/rtl_{A}/*.npz")):
    k = os.path.basename(f)
    g = f"{TF}/results/vltrun_{B}/{k}"
    if not os.path.exists(g):
        print(k, "missing on Verilator")
        continue
    x, y = np.load(f), np.load(g)
    same_draw = all(np.array_equal(x[c], y[c]) for c in ("slot", "cycle", "r", "c", "reg", "bit", "image"))
    dc, df_ = int((x["changed"] != y["changed"]).sum()), int((x["fail"] != y["fail"]).sum())
    hx, hy = json.loads(str(x["head"])), json.loads(str(y["head"]))
    print(k[:-4], "same_draw", same_draw, "n", hx["n"], "changed", hx["changed"], hy["changed"], "diff", dc, "fail", hx["failures"], hy["failures"], "diff", df_,
          "s_icarus %.1f s_vlt %.1f rtl_icarus %.1f rtl_vlt %.1f chain %.1f %.1f ratio_rtl %.1f" % (hx["seconds"], hy["seconds"], hx["rtl_seconds"], hy["rtl_seconds"], hx["chain_seconds"], hy["chain_seconds"], hx["rtl_seconds"] / hy["rtl_seconds"]), flush=True)
    tot["nets"] += 1
    tot["upsets"] += hx["n"]
    tot["changed_diff"] += dc
    tot["fail_diff"] += df_
print("TOTAL", tot)
