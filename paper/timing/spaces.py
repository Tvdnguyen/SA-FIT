"""Per-layer fault space of the RTL Monte Carlo injector: compute edges per pass, as fv_sfi.fault_space."""
import json
import sys
import numpy as np
CODE = "/speed-scratch/n_trinh2/mc_campaign/code_v4/fpga_validation"
sys.path.insert(0, CODE + "/host")
import fv_pack as fp  # noqa: E402
from fv_replay import df_meta  # noqa: E402
from fv_sfi import fault_space  # noqa: E402
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("board_chain", CODE + "/host/board_chain.py")
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)
out = {}
for line in open(sys.argv[1]):
    net, df, pkgp = line.split()
    pkg = bc.load_package(pkgp)
    chunks = df_meta(pkg, 8, df)["chunk"]
    sp = fault_space(pkg, bc, df, 8, chunks)
    lay = np.array([s[0] for s in sp])
    e = np.array([s[3] for s in sp], np.int64)
    n = int(lay.max()) + 1
    out[f"{net}_{df}"] = {"passes_per_layer": [int((lay == l).sum()) for l in range(n)],
                          "edges_per_layer": [int(e[lay == l].sum()) for l in range(n)],
                          "edges2_per_layer": [int((e[lay == l] ** 2).sum()) for l in range(n)],
                          "chunks": [int(c) for c in chunks]}
    print(net, df, out[f"{net}_{df}"], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
