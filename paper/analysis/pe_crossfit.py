"""FIT of the critical PEs without selection bias: the PEs are ranked on one half of the sample and read on the other.

Same strata and estimator as fw_space.py, which is imported unchanged. A split draws one half of every stratum
(register of a layer, or load interval of a layer). The K PEs ranked first on one half are read on the other half, and
the two roles are then exchanged, so that a PE is never read on the samples that selected it. The point value averages
--splits splits. The 95 % interval comes from --boot replicates of a split with a bootstrap inside each half, which keeps
the two halves disjoint. fold5 ranks on four fifths and reads on the fifth left out; it is a check of how much the smaller
ranking sample costs and is reported for that only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv.pop(1))
import fw_space as fs  # noqa: E402

UNIT = 9.09e-5 * 10.0 / 1e8 * 1e6
K = 5


def matrix(strata, masks, P, rng=None):
    M = np.zeros((len(strata), P))
    for j, (s, m) in enumerate(zip(strata, masks)):
        idx = np.flatnonzero(m)
        if idx.size == 0:
            continue
        if rng is not None:
            idx = idx[rng.integers(0, idx.size, idx.size)]
        M[j] = s.N / idx.size * np.bincount(s.pe[idx], weights=s.k[idx].astype(np.float64), minlength=P)
    return M


def read(rank, val, sched):
    order = np.argsort(-rank.sum(0), kind="stable")
    fr = val.sum(0)
    top = order[:K]
    both = {b: val[m].sum() + val[~m][:, top].sum() for b, m in sched.items()}
    return np.cumsum(fr[order]), fr[top].sum(), both


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accw", required=True, type=Path)
    ap.add_argument("--net", required=True)
    ap.add_argument("--df", required=True)
    ap.add_argument("--splits", type=int, default=500)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    mp, P, W = f"{a.net}_{a.df}", 64, fs.ACC_WIDTH[a.df]
    rep = json.loads((a.accw / f"acefit_w_{a.net}" / f"acefit_{mp}_PE8.json").read_text())
    pf = json.loads((a.accw / "pefit_w" / f"pefit_{mp}_PE8.json").read_text())
    strata, _ = fs.load_strata(rep, a.df, W)
    sets = fs.paper_sets(a.accw / f"acefit_w_{a.net}" / "schedule" / f"acebudget_{mp}_PE8.csv", mp)
    sched = {b: np.array([bool(fs.schedule_pred(sets[b]["levels"])(s)) for s in strata]) for b in fs.BUDGETS}
    rng = np.random.default_rng([a.seed, sum(map(ord, mp))])

    full = matrix(strata, [np.ones(s.n, bool) for s in strata], P)
    F = full.sum()
    crit = [8 * r + c for r, c in pf["critical_pes"]]
    order = np.argsort(-full.sum(0), kind="stable")
    if set(order[:K].tolist()) != set(crit):
        raise SystemExit(f"{mp}: critical set {sorted(order[:K].tolist())} differs from pefit {sorted(crit)}")
    if abs(F * 9.09e-5 / rep["n_run"] / (sum(np.array(pf["pe_fit_abs"]).ravel())) - 1) > 1e-6:
        raise SystemExit(f"{mp}: total differs from pefit")
    naive_curve = np.cumsum(full.sum(0)[order]) / F
    naive_both = {b: (full[m].sum() + full[~m][:, order[:K]].sum()) / F for b, m in sched.items()}
    naive_sched = {b: full[m].sum() / F for b, m in sched.items()}

    curve, tmr, both = np.zeros(P), [], {b: [] for b in fs.BUDGETS}
    for _ in range(a.splits):
        ma = [rng.random(s.n) < 0.5 for s in strata]
        A, B = matrix(strata, ma, P), matrix(strata, [~m for m in ma], P)
        for r, v in ((A, B), (B, A)):
            c, t, bo = read(r, v, sched)
            curve += c
            tmr.append(t)
            for b in bo:
                both[b].append(bo[b])
    curve /= 2 * a.splits * F
    bt, bb = [], {b: [] for b in fs.BUDGETS}
    for _ in range(a.boot):
        ma = [rng.random(s.n) < 0.5 for s in strata]
        A, B = matrix(strata, ma, P, rng), matrix(strata, [~m for m in ma], P, rng)
        c1, t1, b1 = read(A, B, sched)
        c2, t2, b2 = read(B, A, sched)
        bt.append(0.5 * (t1 + t2))
        for b in b1:
            bb[b].append(0.5 * (b1[b] + b2[b]))
    fold, nf = 0.0, 0
    for _ in range(max(a.splits // 10, 1)):
        lab = [rng.integers(0, 5, s.n) for s in strata]
        for i in range(5):
            r = matrix(strata, [x != i for x in lab], P)
            v = matrix(strata, [x == i for x in lab], P)
            fold += read(r, v, sched)[1]
            nf += 1
    res = {"map": mp, "W": W, "F": float(F), "fit10_e6": float(F * UNIT), "critical_pes": pf["critical_pes"],
           "naive_tmr_share": float(naive_curve[K - 1]), "naive_tmr_fit10_e6": float(naive_curve[K - 1] * F * UNIT),
           "cf_tmr_share": float(np.mean(tmr) / F), "cf_tmr_fit10_e6": float(np.mean(tmr) * UNIT),
           "cf_tmr_fit10_ci95_e6": [float(np.quantile(bt, 0.025) * UNIT), float(np.quantile(bt, 0.975) * UNIT)],
           "fold5_tmr_share": float(fold / nf / F),
           "sched_removed": {str(b): float(naive_sched[b]) for b in fs.BUDGETS},
           "naive_both": {str(b): float(naive_both[b]) for b in fs.BUDGETS},
           "cf_both": {str(b): float(np.mean(both[b]) / F) for b in fs.BUDGETS},
           "cf_both_ci95": {str(b): [float(np.quantile(bb[b], 0.025) / F), float(np.quantile(bb[b], 0.975) / F)] for b in fs.BUDGETS},
           "naive_curve": naive_curve.tolist(), "cf_curve": curve.tolist(), "splits": a.splits, "boot": a.boot}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if "curve" not in k}))


if __name__ == "__main__":
    main()
