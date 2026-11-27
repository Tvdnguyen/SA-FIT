"""Dump a worked example of Stage 2 -> Stage 3 for the FIT explainer page (traffic-sign CNN, IS, 8x8, layer 2).
Read-only on the run directories; prints the per-register population, sample and mean failing bits from the
acefit json (32-bit and 19-bit), the keys of the per-sample npz, and a few real sample rows."""
import json, glob, sys
import numpy as np
R32 = "/speed-scratch/n_trinh2/SEULine/runs/2026-10-23"
J32 = f"{R32}/acefit_1515071/acefit_traffic_sign_net_IS_PE8.json"
JW = "/speed-scratch/n_trinh2/Framework_thesis/runs/2026-10-28/accwidth/acefit_w_traffic_sign_net/acefit_traffic_sign_net_IS_PE8.json"
for tag, path in (("32-bit", J32), ("19-bit", JW)):
    j = json.load(open(path))
    print(f"== {tag} {path}")
    print("n_run", j.get("n_run"), "fit_bit", j.get("fit_bit"), "fit_rel_total", j.get("fit_rel_total"),
          "fit_abs_total", j.get("fit_abs_total"), "F", j.get("fail_bitcycles_per_inference"))
    for L in j["layers"]:
        regs = L.get("registers", {})
        line = [f"L{L['layer']} cycles={L.get('cycles')} n_ace={L.get('n_ace')} n_gate={L.get('n_gate')} fit_rel={L.get('fit_rel'):.5f} fit_rel_gate={L.get('fit_rel_gate')} F={L.get('fail_bitcycles_per_inference')}"]
        for g, d in regs.items():
            line.append(f"   {g}: N={d.get('n_ace')} n={d.get('samples')} mean_k={d.get('mean_k')} fit_rel={d.get('fit_rel')} gate_samples={d.get('gate_samples')} gate_mean_k={d.get('gate_mean_k')} gate_fit_rel={d.get('gate_fit_rel')}")
        print("\n".join(line))
files = sorted(glob.glob(f"{R32}/acepop_151506[9]/traffic_sign_net_IS/acepop8/L02_b*.npz") + glob.glob(f"{R32}/acepop_1515070/traffic_sign_net_IS/acepop8/L02_b*.npz"))
print("== npz files", len(files))
z = np.load(files[0], allow_pickle=True)
for k in z.files:
    a = z[k]
    print("key", k, a.dtype, a.shape, (a[:6].tolist() if a.ndim >= 1 and a.size < 10**7 else a))
print("json", open(files[0].replace(".npz", ".json")).read())
