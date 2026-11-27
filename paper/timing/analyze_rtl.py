"""RTL reference in the frame: time per upset, split, from the fv_mc heads."""
import glob
import json
import os
import sys
import numpy as np
TF, J = sys.argv[1], sys.argv[2]
out = {}
ROOT = sys.argv[3] if len(sys.argv) > 3 else "rtl"
for f in sorted(glob.glob(f"{TF}/results/{ROOT}_{J}/*.npz")):
    z = np.load(f)
    h = json.loads(str(z["head"]))
    k = os.path.basename(f)[:-4]
    h["ms_per_upset"] = 1000 * h["seconds"] / h["n"]
    h["rtl_ms_per_pass"] = 1000 * h["rtl_seconds"] / max(h["rtl_passes"], 1)
    h["chain_ms_per_upset"] = 1000 * h["chain_seconds"] / h["n"]
    h["changed_share"] = h["changed"] / h["n"]
    h["layer_share"] = {int(a): int(b) for a, b in zip(*np.unique(z["layer"], return_counts=True))}
    out[k] = h
    print(k, {x: (round(h[x], 3) if isinstance(h[x], float) else h[x]) for x in ("n", "failures", "changed", "seconds", "rtl_seconds", "chain_seconds", "rtl_passes", "ms_per_upset", "rtl_ms_per_pass", "chain_ms_per_upset", "space_bitcycles", "passes")}, flush=True)
json.dump(out, open(f"{TF}/results/rtl_summary_{J}.json", "w"), indent=1)
