"""Per-PE FIT of the array from the layer-FIT samples of ``acefit``.

The layer estimator of ``acefit`` is a post-stratified mean over the registers g

    FIT_l / FIT_bit = sum_g (N_lg / N_run) * (1 / n_lg) * sum_{i in g} k_i   (+ the load-cycle stratum)

and every sample carries the PE (r, c) it was drawn at. Splitting each stratum sum by PE gives

    FIT_lp / FIT_bit = sum_g (N_lg / N_run) * (1 / n_lg) * sum_{i in g, PE(i) = p} k_i

which is unbiased for the PE's share (samples are uniform over the stratum) and sums over the
64 PEs to FIT_l exactly; the script refuses to write if it does not. FIT_p = sum_l FIT_lp.
Intervals: bootstrap within each (layer, register) stratum, the same draws for every PE, so the
top-K membership frequency of each PE is read off the same replicates.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

NAMES = ("input", "weight", "partial_sum")


def popcount(x) -> np.ndarray:
    x = np.asarray(x, np.uint64)
    c = np.zeros(x.shape, np.int64)
    for b in range(32):
        c += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    return c


def load(roots, mp, l, sub, keys):
    zs = []
    for root in roots:
        zs += [np.load(f) for f in sorted(glob.glob(f"{root}/{mp}/{sub}/L{l:02d}_b*.npz"))]
    if not zs:
        return None
    return {k: np.concatenate([z[k] for z in zs]) for k in keys}, zs[0]


def pick(roots, mp, names):
    for n in names:
        if any(glob.glob(f"{r}/{mp}/{n}/L*_b*.npz") for r in roots):
            return n
    raise FileNotFoundError(f"{mp}: none of {names} under {roots}")


def one_map(acefit_json: Path, B: int, K: int, rng) -> dict:
    rep = json.loads(acefit_json.read_text())
    mp, R, n_run, roots = rep["map"], int(rep["pe"]), int(rep["n_run"]), rep["roots"]
    pop, gat = pick(roots, mp, ("acepop8", "acepop")), pick(roots, mp, ("acegate8", "acegate"))
    L = len(rep["layers"])
    fit_lp = np.zeros((L, R, R))
    draws = np.zeros((B, L, R, R))
    SPL = 50
    halves = np.zeros((SPL, 2, R * R))
    for lay in rep["layers"]:
        l = lay["layer"]
        cat, z0 = load(roots, mp, l, pop, ["reg", "r", "c", "fail_exact"])
        n_ace = z0["n_ace_per_register"].astype(np.int64)
        k = popcount(cat["fail_exact"]).astype(np.float64)
        reg, pe = cat["reg"].astype(np.int64), cat["r"].astype(np.int64) * R + cat["c"].astype(np.int64)
        strata = [(n_ace[g] / n_run, k[reg == g], pe[reg == g]) for g in range(3) if (reg == g).any()]
        g8 = load(roots, mp, l, gat, ["r", "c", "fail_exact"])
        if g8 is not None:
            gc, gz = g8
            strata.append((int(gz["n_gate"]) / n_run, popcount(gc["fail_exact"]).astype(np.float64),
                           gc["r"].astype(np.int64) * R + gc["c"].astype(np.int64)))
        for w, kk, pp in strata:
            n = kk.size
            fit_lp[l] += (w / n * np.bincount(pp, weights=kk, minlength=R * R)).reshape(R, R)
            for s in range(SPL):
                half = rng.random(n) < 0.5
                for hh, msk in enumerate((half, ~half)):
                    if msk.any():
                        halves[s, hh] += w / msk.sum() * np.bincount(pp[msk], weights=kk[msk], minlength=R * R)
            for s in range(0, B, 50):
                e = min(B, s + 50)
                idx = rng.integers(0, n, size=(e - s, n))
                for j in range(e - s):
                    draws[s + j, l] += (w / n * np.bincount(pp[idx[j]], weights=kk[idx[j]],
                                                            minlength=R * R)).reshape(R, R)
        if not np.isclose(fit_lp[l].sum(), lay["fit_rel"], rtol=1e-9, atol=1e-12):
            raise ValueError(f"{mp} L{l}: PE sum {fit_lp[l].sum()} != layer FIT {lay['fit_rel']}")
    fb = float(rep["fit_bit"])
    fit_p = fit_lp.sum(0)
    dp = draws.sum(1).reshape(B, -1)
    order = np.argsort(fit_p.ravel())[::-1]
    topk = order[:K]
    inK = np.zeros(R * R)
    for b in range(B):
        inK[np.argsort(dp[b])[::-1][:K]] += 1
    tot = float(fit_p.sum())
    kshare = dp[:, topk].sum(1) / dp.sum(1)
    flat = fit_p.ravel()
    ovl = [len(set(np.argsort(halves[s, 0])[::-1][:K]) & set(np.argsort(halves[s, 1])[::-1][:K])) for s in range(SPL)]
    nz = flat[flat > 0]
    return {
        "map": mp, "pe": R, "fit_bit": fb, "pop_dir": pop, "gate_dir": gat, "acefit": str(acefit_json),
        "array_fit_abs": tot * fb,
        "pe_fit_abs": (fit_p * fb).tolist(),
        "pe_fit_abs_ci95": [(np.quantile(dp, 0.025, axis=0) * fb).reshape(R, R).tolist(),
                            (np.quantile(dp, 0.975, axis=0) * fb).reshape(R, R).tolist()],
        "layer_pe_fit_abs": (fit_lp * fb).tolist(),
        "critical_pes": [[int(i // R), int(i % R)] for i in topk],
        "critical_fit_abs": float(flat[topk].sum() * fb),
        "critical_share": float(flat[topk].sum() / tot) if tot else 0.0,
        "critical_share_ci95": [float(np.quantile(kshare, 0.025)), float(np.quantile(kshare, 0.975))],
        "topk_frequency": (inK / B).reshape(R, R).tolist(),
        "max_over_mean": float(flat.max() / flat.mean()) if tot else 0.0,
        "gini": float(np.abs(flat[:, None] - flat[None, :]).sum() / (2 * flat.size ** 2 * flat.mean())) if tot else 0.0,
        "share_by_k": {str(k): float(flat[order[:k]].sum() / tot) if tot else 0.0 for k in (1, 3, 5, 8, 16)},
        "split_half_overlap_mean": float(np.mean(ovl)), "split_half_overlap_min": int(min(ovl)),
        "n_pe_zero": int((flat == 0).sum()), "max_over_min_nonzero": float(nz.max() / nz.min()) if nz.size else 0.0,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--acefit", nargs="+", required=True, help="acefit run dirs")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261027)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = ["map,pe,array_fit_abs,critical_fit_abs,critical_share,share_lo,share_hi,max_over_mean,gini,overlap_mean,overlap_min,n_pe_zero,max_over_min_nz,critical_pes"]
    for d in a.acefit:
        for f in sorted(Path(d).glob("acefit_*_PE*.json")):
            r = one_map(f, a.boot, a.k, rng)
            (out / f"pefit_{r['map']}_PE{r['pe']}.json").write_text(json.dumps(r, indent=1))
            rows.append(f"{r['map']},{r['pe']},{r['array_fit_abs']:.6g},{r['critical_fit_abs']:.6g},"
                        f"{r['critical_share']:.4f},{r['critical_share_ci95'][0]:.4f},{r['critical_share_ci95'][1]:.4f},"
                        f"{r['max_over_mean']:.3f},{r['gini']:.3f},"
                        f"{r['split_half_overlap_mean']:.2f},{r['split_half_overlap_min']},{r['n_pe_zero']},{r['max_over_min_nonzero']:.1f},"
                        + " ".join(f"({p[0]};{p[1]})" for p in r["critical_pes"]))
            print(rows[-1], flush=True)
    (out / "pefit_summary.csv").write_text("\n".join(rows) + "\n")
    fig_pemap(out)
    return 0


def fig_pemap(out: Path, maps=(("lenet5_IS", "LeNet-5"), ("cifar_colt_IS", "COLT"), ("vgg16_IS", "VGG-16"))):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    got = [(json.loads((out / f"pefit_{m}_PE8.json").read_text()), t) for m, t in maps
           if (out / f"pefit_{m}_PE8.json").exists()]
    if not got:
        return
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, axs = plt.subplots(1, len(got), figsize=(3.5, 1.45), constrained_layout=True)
    for ax, (r, title) in zip(np.atleast_1d(axs), got):
        v = np.array(r["pe_fit_abs"]) / 1e-4
        im = ax.imshow(v, cmap="Reds", vmin=0, vmax=v.max(), interpolation="nearest")
        for rr, cc in r["critical_pes"]:
            ax.add_patch(Rectangle((cc - 0.5, rr - 0.5), 1, 1, fill=False, lw=1.0, ec="black"))
        ax.set_title(title, fontsize=8, pad=2)
        ax.set_xticks([0, 7])
        ax.set_yticks([0, 7])
        ax.tick_params(length=1.5, pad=1, labelsize=6.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=6, length=1.5, pad=1)
    fig.savefig(out / "fig_pemap.pdf")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
