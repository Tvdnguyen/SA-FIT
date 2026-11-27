"""Residual FIT of the layer redundancy schedule combined with register TMR of the K critical PEs, eq. (residual):
FIT_res = sum over the layers outside the schedule and the PEs outside the critical set of FIT_{l,p}.

removed(both) = removed(schedule) + removed(TMR) - overlap, overlap = FIT_{l,p} of the scheduled layers on the critical
PEs. The schedule removals are those of the protection table (acebudget, policy framework); a level-2 layer keeps its
weight-register FIT, which is zero for a layer on row 0 and small for VGG-16 layers 10-15, so that counting the whole
FIT_{l,p} of a level-2 layer in the overlap gives a lower bound of removed(both).

python combo.py <accwidth root> <fw_space_summary.csv> <out.json>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

root, summ, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
SEL = {"lenet5": "WS", "cifar_colt": "IS", "resnet8": "IS", "alexnet": "WS", "vgg16": "IS",
       "traffic_sign_net": "IS", "kws_cnn": "WS"}
SCHED = {"lenet5": (0.252608, 0.672276), "cifar_colt": (0.837530, 0.932603), "resnet8": (0.122233, 0.287804),
         "alexnet": (0.028931, 0.577225), "vgg16": (0.104531, 0.414636), "traffic_sign_net": (0.243027, 0.306992),
         "kws_cnn": (0.008841, 0.114127)}
rows = {r["network"]: r for r in csv.DictReader(open(summ))}
rep = {}
for net, df in SEL.items():
    m = f"{net}_{df}"
    pf = json.loads((root / "pefit_w" / f"pefit_{m}_PE8.json").read_text())
    af = json.loads((root / f"acefit_w_{net}" / f"acefit_{m}_PE8.json").read_text())
    lp = np.array(pf["layer_pe_fit_abs"])          # (L, 8, 8), FIT at full utilization
    tot = lp.sum()
    K = [8 * r + c for r, c in pf["critical_pes"]]
    flat = lp.reshape(lp.shape[0], -1)
    r_tmr = flat[:, K].sum() / tot
    fit10 = tot * af["n_run"] * 10 / 1e8 * 1e6
    out_net = {"map": m, "fit10_e6": fit10, "tmr_removed": r_tmr, "critical_pes": pf["critical_pes"]}
    for b, rs in zip(("10", "25"), SCHED[net]):
        L1 = [int(x) for x in rows[net][f"sched{b}_level1"].split()] if rows[net][f"sched{b}_level1"].strip() else []
        L2 = [int(x) for x in rows[net][f"sched{b}_level2"].split()] if rows[net][f"sched{b}_level2"].strip() else []
        Ls = L1 + L2
        ov = flat[Ls][:, K].sum() / tot if Ls else 0.0
        sched_l1 = flat[L1].sum() / tot if L1 else 0.0
        both = rs + r_tmr - ov
        out_net[f"sched{b}"] = {"level1": L1, "level2": L2, "removed": rs, "level1_share_check": sched_l1,
                                "added_cycles_pct": float(rows[net][f"sched{b}_added_cycles_pct"]),
                                "overlap": ov, "both_removed": both, "both_residual_fit10_e6": fit10 * (1 - both)}
        print(f"{net:17s} {df} budget {b}%: L1={L1} L2={L2} sched {100*rs:5.1f} % (L1 share {100*sched_l1:5.1f}) "
              f"TMR {100*r_tmr:5.1f} % overlap {100*ov:5.1f} % -> both {100*both:5.1f} % ; "
              f"FIT {fit10:.4g} -> {fit10*(1-both):.4g} (x1e-6), cycles {rows[net][f'sched{b}_added_cycles_pct']}")
    rep[net] = out_net
out.write_text(json.dumps(rep, indent=1))
