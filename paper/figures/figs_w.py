"""Figures and counts of the results section on the configurations selected with the accumulator of W bits.

  fig_layerfit.pdf       FIT of every layer, three dataflows, 32-bit bars (light) with the W-bit bars inside
  fig_concentration.pdf  (a) layer schedule, (b) TMR of the K PEs ranked first, selected configuration at W bits
  fig_pemap_rep.pdf      PE heatmaps of COLT (IS), traffic-sign CNN (IS), AlexNet (WS) at W bits
  fig_pemap_sel.pdf      PE heatmaps of the seven selected configurations at W bits
  kcounts.csv            PEs ranked first needed to remove 50 % and 90 % of the array FIT, at 32 and W bits

python figs_w.py --acefit32 <dir>... --accw <accwidth root> --pefit32 <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

NETS = [("lenet5", "LeNet-5"), ("cifar_colt", "COLT"), ("traffic_sign_net", "Traffic-sign CNN"),
        ("kws_cnn", "Keyword-spotting CNN"), ("resnet8", "ResNet-8"), ("alexnet", "AlexNet"), ("vgg16", "VGG-16")]
DFS = ["IS", "OS", "WS"]
COLORS = {"IS": "#0072B2", "OS": "#E69F00", "WS": "#009E73"}
SEL_W = [("cifar_colt", "IS", "COLT (IS)"), ("alexnet", "WS", "AlexNet (WS)"), ("lenet5", "WS", "LeNet-5 (WS)"),
         ("traffic_sign_net", "IS", "Traffic-sign (IS)"), ("vgg16", "IS", "VGG-16 (IS)"),
         ("resnet8", "IS", "ResNet-8 (IS)"), ("kws_cnn", "WS", "Keyword-spotting (WS)")]
SEL_32 = {"lenet5": "WS", "cifar_colt": "OS", "traffic_sign_net": "IS", "kws_cnn": "OS", "resnet8": "IS",
          "alexnet": "OS", "vgg16": "OS"}
LINE = ["#8A2C2C", "#C8842C", "#2F5E92", "#2E7D5A", "#7B5EA7", "#5A6270", "#3A8FA3"]
REP = [("cifar_colt_IS", "COLT, IS"), ("traffic_sign_net_IS", "Traffic sign, IS"), ("alexnet_WS", "AlexNet, WS")]
SEL_MAPS = [("lenet5_WS", "LeNet-5, WS"), ("cifar_colt_IS", "COLT, IS"), ("traffic_sign_net_IS", "Traffic sign, IS"),
            ("kws_cnn_WS", "Keyword sp., WS"), ("resnet8_IS", "ResNet-8, IS"), ("alexnet_WS", "AlexNet, WS"),
            ("vgg16_IS", "VGG-16, IS")]


def load_maps(dirs):
    maps = {}
    for d in dirs:
        for f in sorted(Path(d).glob("acefit_*_PE8.json")):
            j = json.loads(f.read_text())
            maps[j["map"]] = j
    return maps


def fig_layerfit(m32, mw, path):
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.3))
    axes = axes.ravel()
    for ax, (net, name) in zip(axes, NETS):
        nl = max(len(m32[f"{net}_{df}"]["layers"]) for df in DFS)
        w = 0.27
        for d, df in enumerate(DFS):
            for maps, alpha, lab in ((m32, 0.30, f"{df}, 32 bits"), (mw, 1.0, f"{df}, $W$ bits")):
                j = maps[f"{net}_{df}"]
                xs = [L["layer"] + (d - 1) * w for L in j["layers"]]
                s = j["fit_bit"] * 1e4
                ys = [L["fit_rel"] * s for L in j["layers"]]
                lo = [(L["fit_rel"] - L["fit_rel_ci95"][0]) * s for L in j["layers"]]
                hi = [(L["fit_rel_ci95"][1] - L["fit_rel"]) * s for L in j["layers"]]
                ax.bar(xs, ys, width=w * (0.92 if alpha < 1 else 0.6), color=COLORS[df], alpha=alpha,
                       label=lab, linewidth=0)
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#333333", elinewidth=0.5, capsize=0)
        ax.set_title(name, fontsize=7.5, pad=2)
        step = 1 if nl <= 10 else 3
        ax.set_xticks(range(0, nl, step))
        ax.set_xticklabels([str(i) for i in range(0, nl, step)], fontsize=6)
        ax.tick_params(axis="y", labelsize=6, length=2)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color="#dddddd", linewidth=0.4)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[len(NETS):]:
        ax.axis("off")
    h, lab = axes[0].get_legend_handles_labels()
    order = [0, 2, 4, 1, 3, 5]
    axes[-1].legend([h[i] for i in order], [lab[i] for i in order], loc="center", frameon=False, ncol=2,
                    title="Dataflow, accumulator", fontsize=6.5, title_fontsize=7)
    fig.supxlabel("Layer", fontsize=7, y=0.01)
    fig.supylabel(r"FIT of the layer ($\times10^{-4}$)", fontsize=7, x=0.005)
    fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.5)
    fig.savefig(path)
    plt.close(fig)


def budget_curve(sdir, net, df):
    rows = [r for r in csv.DictReader(open(f"{sdir}/acebudget_{net}_{df}_PE8.csv"))
            if r["policy"] == "framework" and r["over_budget"] == "0"]
    pts = sorted({(float(r["added_cycles_pct"]), 100 * float(r["removal"])) for r in rows})
    x, y = [0.0], [0.0]
    for a, b in pts:
        if b > y[-1]:
            x += [a, a]
            y += [y[-1], b]
    x.append(100.0)
    y.append(y[-1])
    return np.array(x), np.array(y)


def pe_vec(pdir, m):
    return np.array(json.loads((Path(pdir) / f"pefit_{m}_PE8.json").read_text())["pe_fit_abs"]).ravel()


def pe_curve(f):
    s = np.sort(f)[::-1] / f.sum()
    return np.arange(0, f.size + 1), 100 * np.concatenate([[0.0], np.cumsum(s)])


def k_for(f, share):
    c = np.cumsum(np.sort(f)[::-1]) / f.sum()
    return int(np.searchsorted(c, share - 1e-12) + 1)


def fig_concentration(accw, path):
    plt.rcParams.update({"font.family": "serif", "font.size": 7})
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.9), constrained_layout=True)
    for (net, df, name), col in zip(SEL_W, LINE):
        x, y = budget_curve(f"{accw}/acefit_w_{net}/schedule", net, df)
        a.plot(x, y, color=col, lw=1.0, label=name)
        k, c = pe_curve(pe_vec(f"{accw}/pefit_w", f"{net}_{df}"))
        b.plot(k, c, color=col, lw=1.0)
    a.plot([0, 100], [0, 100], ls="--", color="#9AA4B2", lw=0.8)
    b.plot([0, 64], [0, 100], ls="--", color="#9AA4B2", lw=0.8)
    for ax in (a, b):
        ax.set_ylim(0, 101)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(color="#E3E6EA", lw=0.4)
        ax.tick_params(length=2, pad=1.5)
    a.set_xlim(0, 50)
    a.axvline(10, color="#1C2636", lw=0.5, ls=":")
    a.axvline(25, color="#1C2636", lw=0.5, ls=":")
    a.set_xlabel("Added cycles (%)", labelpad=1)
    a.set_ylabel("FIT removed (%)", labelpad=1)
    a.set_title("(a) Layer schedule", fontsize=7, pad=2)
    b.set_xlim(0, 64)
    b.set_xticks([0, 5, 16, 32, 48, 64])
    b.axvline(5, color="#1C2636", lw=0.5, ls=":")
    b.set_xlabel("Hardened PEs $K$", labelpad=1)
    b.set_title("(b) TMR of the critical PEs", fontsize=7, pad=2)
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=5.6,
               frameon=False, handlelength=1.4, columnspacing=0.9)
    fig.savefig(path)
    plt.close(fig)


def fig_pemap(pdir, maps, width, path):
    plt.rcParams.update({"font.family": "serif", "font.size": 7})
    fig, axs = plt.subplots(1, len(maps), figsize=(width, 1.38), constrained_layout=True)
    for ax, (m, title) in zip(axs, maps):
        r = json.loads((Path(pdir) / f"pefit_{m}_PE8.json").read_text())
        v = np.array(r["pe_fit_abs"]) / 1e-5
        im = ax.imshow(v, cmap="Reds", vmin=0, vmax=v.max(), interpolation="nearest")
        for rr, cc in r["critical_pes"]:
            ax.add_patch(Rectangle((cc - 0.5, rr - 0.5), 1, 1, fill=False, lw=0.9, ec="black"))
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.set_xticks([0, 7])
        ax.set_yticks([0, 7])
        ax.tick_params(length=1.5, pad=1, labelsize=5.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acefit32", nargs="+", required=True)
    ap.add_argument("--accw", required=True)
    ap.add_argument("--pefit32", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m32 = load_maps(a.acefit32)
    mw = load_maps(sorted(Path(a.accw).glob("acefit_w_*")))
    fig_layerfit(m32, mw, a.out / "fig_layerfit.pdf")
    fig_concentration(a.accw, a.out / "fig_concentration.pdf")
    fig_pemap(f"{a.accw}/pefit_w", REP, 3.5, a.out / "fig_pemap_rep.pdf")
    fig_pemap(f"{a.accw}/pefit_w", SEL_MAPS, 7.16, a.out / "fig_pemap_sel.pdf")
    with open(a.out / "kcounts.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["width", "map", "array_fit", "top5_share", "k50", "k90", "max_over_mean"])
        for net, df, _ in SEL_W:
            f = pe_vec(f"{a.accw}/pefit_w", f"{net}_{df}")
            wr.writerow(["W", f"{net}_{df}", f"{f.sum():.4g}", f"{np.sort(f)[::-1][:5].sum() / f.sum():.4f}",
                         k_for(f, 0.5), k_for(f, 0.9), f"{f.max() / f.mean():.2f}"])
        for net, df in SEL_32.items():
            f = pe_vec(a.pefit32, f"{net}_{df}")
            wr.writerow(["32", f"{net}_{df}", f"{f.sum():.4g}", f"{np.sort(f)[::-1][:5].sum() / f.sum():.4f}",
                         k_for(f, 0.5), k_for(f, 0.9), f"{f.max() / f.mean():.2f}"])
    for net, _ in NETS:
        for df in DFS:
            j32, jw = m32[f"{net}_{df}"], mw[f"{net}_{df}"]
            print(net, df, "layers", len(j32["layers"]), len(jw["layers"]),
                  "fit_rel", round(j32["fit_rel_total"], 2), round(jw["fit_rel_total"], 2))
    print(open(a.out / "kcounts.csv").read())


if __name__ == "__main__":
    main()
