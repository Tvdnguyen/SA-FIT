"""ENFOR-SA traces of the published design: failure fraction per fault-input, mask shares, two-way bootstrap."""
import csv
import glob
import json
import sys
import numpy as np
TF, J = sys.argv[1], sys.argv[2]
out = {}
rng = np.random.default_rng(20261106)
for f in sorted(glob.glob(f"{TF}/results/enfor_ours/*/*_bs32_{J}/trace/*.csv")):
    rows = [l.rstrip("\n").split("\t") for l in open(f) if not l.startswith("#")]
    hdr, rows = rows[0], rows[1:]
    idx = {h: i for i, h in enumerate(hdr)}
    a = np.array([[int(float(r[idx[k]])) for k in ("input_id", "fault_tag", "sdc1", "gemm_msk", "target")] for r in rows], np.int64)
    inputs, ii = np.unique(a[:, 0], return_inverse=True)
    faults, fi = np.unique(a[:, 1], return_inverse=True)
    Y = np.zeros((faults.size, inputs.size), np.float64)
    N = np.zeros_like(Y)
    np.add.at(Y, (fi, ii), a[:, 2])
    np.add.at(N, (fi, ii), 1)
    p = Y.sum() / N.sum()
    B = 400
    est = np.zeros(B)
    for b in range(B):
        wf = rng.multinomial(faults.size, np.ones(faults.size) / faults.size)
        wi = rng.multinomial(inputs.size, np.ones(inputs.size) / inputs.size)
        est[b] = wf @ Y @ wi / max(wf @ N @ wi, 1)
    se = est.std(ddof=1)
    iid = np.sqrt(max(p * (1 - p), 1e-30) / N.sum())
    tag = f.split("/")[-3]
    res = {"file": f, "fault_inputs": int(N.sum()), "faults": int(faults.size), "inputs": int(inputs.size), "p_sdc1": float(p),
           "gemm_masked_share": float(a[:, 3].mean()), "two_way_se": float(se), "rel_se_two_way": float(se / p) if p else None,
           "rel_se_iid": float(iid / p) if p else None, "design_effect": float((se / iid) ** 2) if p else None,
           "faults_with_any_failure": int((Y.sum(axis=1) > 0).sum()), "target_counts": {int(k): int(v) for k, v in zip(*np.unique(a[:, 4], return_counts=True))}}
    r = glob.glob(f"{TF}/results/enfor_ours/{tag}.json")
    if r:
        j = json.load(open(r[0]))
        res.update({"cpu_s": j["cpu_s"], "cpu_ms_per_fault_input": j["cpu_ms_per_fault_input"]})
    out[tag] = res
    print(tag, json.dumps(res), flush=True)
json.dump(out, open(f"{TF}/results/enfor_summary_{J}.json", "w"), indent=1)
