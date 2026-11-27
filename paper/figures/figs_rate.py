"""Result figures with every FIT at the workload of the paper, f = 10 inferences per second on a 100 MHz array
(eq. fitrate: FIT_bit * f / f_clk * F), in units of 1e-6 FIT, so that the figures and the tables share one unit.

  fig_layerfit.pdf       FIT of every layer, three dataflows, 32-bit bars (light) with the W-bit bars inside; the
                         title names the selected dataflow, its critical layer and that layer's share of the FIT,
                         and the W-bit bar of that layer is outlined
  fig_pemap_rep.pdf      PE heatmaps of COLT (IS), traffic-sign CNN (IS), AlexNet (WS) at W bits
  fig_concentration.pdf  FIT removed against the share protected, read at the budgets of the protection table
  stdout                 per-map sums at 10/s (check against the dataflow table) and the marked points

python figs_rate.py --acefit32 <dir>... --accw <accwidth root> --out <dir>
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

F_INF, F_CLK = 10.0, 1e8
NETS = [("lenet5", "LeNet-5"), ("cifar_colt", "COLT"), ("traffic_sign_net", "Traffic-sign CNN"),
        ("kws_cnn", "Keyword-spotting CNN"), ("resnet8", "ResNet-8"), ("alexnet", "AlexNet"), ("vgg16", "VGG-16")]
DFS = ["IS", "OS", "WS"]
COLORS = {"IS": "#0072B2", "OS": "#E69F00", "WS": "#009E73"}
SEL = {"lenet5": "WS", "cifar_colt": "IS", "traffic_sign_net": "IS", "kws_cnn": "WS", "resnet8": "IS",
       "alexnet": "WS", "vgg16": "IS"}
BOTTOM_RATIOS = [10, 8, 16]
SEL_W = [("cifar_colt", "IS", "COLT (IS)"), ("alexnet", "WS", "AlexNet (WS)"), ("lenet5", "WS", "LeNet-5 (WS)"),
         ("traffic_sign_net", "IS", "Traffic-sign (IS)"), ("vgg16", "IS", "VGG-16 (IS)"),
         ("resnet8", "IS", "ResNet-8 (IS)"), ("kws_cnn", "WS", "Keyword-spotting (WS)")]
LINE = ["#8A2C2C", "#C8842C", "#2F5E92", "#2E7D5A", "#7B5EA7", "#5A6270", "#3A8FA3"]
REP = [("cifar_colt_IS", "COLT, IS"), ("traffic_sign_net_IS", "Traffic sign, IS")]


def load_maps(dirs):
    maps = {}
    for d in dirs:
        for f in sorted(Path(d).glob("acefit_*_PE8.json")):
            j = json.loads(f.read_text())
            maps[j["map"]] = j
    return maps


def rate(j):
    """1e-6 FIT at f per unit of fit_rel (FIT_bit * fit_rel is the FIT at full utilization)."""
    return j["fit_bit"] * j["n_run"] * F_INF / F_CLK * 1e6


def layer_vals(j):
    s = rate(j)
    x = np.array([L["layer"] for L in j["layers"]])
    y = np.array([L["fit_rel"] for L in j["layers"]]) * s
    return x, y


def nlayers(m, net):
    return max(len(m[f"{net}_{df}"]["layers"]) for df in DFS)


def style(ax, title, nl, size):
    ax.set_title(title, fontsize=size, pad=2)
    ax.set_xticks(range(nl))
    ax.set_xticklabels([str(i) for i in range(nl)], fontsize=5.5 if nl > 10 else 6)
    ax.set_xlim(-0.6, nl - 0.4)
    ax.tick_params(axis="y", labelsize=6, length=2, pad=1.5)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.grid(axis="y", color="#dddddd", linewidth=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def grid(fig, top_h, bot_h):
    top, bot = fig.subfigures(2, 1, height_ratios=[top_h, bot_h])
    axt = top.subplots(1, 4)
    axb = bot.subplots(1, 3, gridspec_kw={"width_ratios": BOTTOM_RATIOS})
    return list(axt) + list(axb)


def fig_layerfit(m32, mw, path):
    fig = plt.figure(figsize=(7.16, 3.2), layout="constrained")
    axes = grid(fig, 1.0, 1.12)
    w = 0.27
    rows = []
    for ax, (net, name) in zip(axes, NETS):
        for d, df in enumerate(DFS):
            x, y = layer_vals(m32[f"{net}_{df}"])
            ax.bar(x + (d - 1) * w, y, width=w * 0.92, color=COLORS[df], alpha=0.30, linewidth=0,
                   label=f"{df}, 32 bits")
            x, y = layer_vals(mw[f"{net}_{df}"])
            ax.bar(x + (d - 1) * w, y, width=w * 0.6, color=COLORS[df], linewidth=0, label=f"{df}, $W$ bits")
        sel = SEL[net]
        x, y = layer_vals(mw[f"{net}_{sel}"])
        c = int(np.argmax(y))
        share = y[c] / y.sum()
        ax.bar([x[c] + (DFS.index(sel) - 1) * w], [y[c]], width=w * 0.6, fill=False, edgecolor="black",
               linewidth=0.8, label="critical layer")
        style(ax, name, nlayers(m32, net), 7.5)
        ax.set_title(f"{name}\nselected {sel}: layer {int(x[c])}, {100 * share:.1f} %", fontsize=7.0, pad=2,
                     linespacing=1.15)
        rows.append((net, sel, int(x[c]), share, y.sum()))
    h, lab = axes[0].get_legend_handles_labels()
    order = [0, 2, 4, 1, 3, 5, 6]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="outside upper center", ncol=7,
               frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=1.4)
    fig.supxlabel("Layer", fontsize=7)
    fig.supylabel(r"FIT of the layer ($\times10^{-6}$)", fontsize=7)
    fig.savefig(path)
    plt.close(fig)
    return rows


def fig_pemap(accw, mw, maps, width, path):
    fig, axs = plt.subplots(1, len(maps), figsize=(width, 1.38), constrained_layout=True)
    out = []
    for ax, (m, title) in zip(axs, maps):
        r = json.loads((Path(accw) / "pefit_w" / f"pefit_{m}_PE8.json").read_text())
        j = mw[m]
        v = np.array(r["pe_fit_abs"]) * j["n_run"] * F_INF / F_CLK * 1e6
        im = ax.imshow(v, cmap="Reds", vmin=0, vmax=v.max(), interpolation="nearest")
        for rr, cc in r["critical_pes"]:
            ax.add_patch(Rectangle((cc - 0.5, rr - 0.5), 1, 1, fill=False, lw=1.2, ec="black"))
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.set_xticks([0, 7])
        ax.set_yticks([0, 7])
        ax.tick_params(length=1.5, pad=1, labelsize=5.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
        out.append((m, float(v.sum()), float(v.max())))
    fig.savefig(path)
    plt.close(fig)
    return out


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


def at(x, y, b):
    """Removal of the best subset within the budget b: the curve value just at b."""
    return float(y[np.nonzero(x <= b)[0][-1]])


def pe_curve(f):
    s = np.sort(f)[::-1] / f.sum()
    return np.arange(0, f.size + 1), 100 * np.concatenate([[0.0], np.cumsum(s)])


def fig_concentration(accw, path, cfdir):
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.9), constrained_layout=True)
    pts = []
    for (net, df, name), col in zip(SEL_W, LINE):
        x, y = budget_curve(f"{accw}/acefit_w_{net}/schedule", net, df)
        a.plot(x, y, color=col, lw=1.0, label=name)
        r10, r25 = at(x, y, 10.0), at(x, y, 25.0)
        a.plot([10, 25], [r10, r25], ls="none", marker="o", ms=2.6, color=col)
        cf = json.loads((Path(cfdir) / f"cf_{net}_{df}.json").read_text())["cf_curve"]
        c = 100 * np.concatenate([[0.0], np.array(cf)])
        k = np.arange(c.size)
        b.plot(k, c, color=col, lw=1.0)
        b.plot([5], [c[5]], ls="none", marker="o", ms=2.6, color=col)
        pts.append((net, df, r10, r25, float(c[5])))
    a.plot([0, 100], [0, 100], ls="--", color="#9AA4B2", lw=0.8)
    b.plot([0, 64], [0, 100], ls="--", color="#9AA4B2", lw=0.8)
    for ax in (a, b):
        ax.set_ylim(0, 101)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(color="#E3E6EA", lw=0.4)
        ax.tick_params(length=2, pad=1.5)
    a.set_xlim(0, 30)
    a.set_xticks([0, 10, 20, 30])
    a.axvline(10, color="#1C2636", lw=0.5, ls=":")
    a.axvline(25, color="#1C2636", lw=0.5, ls=":")
    a.set_xlabel("Added cycles (%)", labelpad=1)
    a.set_ylabel("FIT removed (%)", labelpad=1)
    a.set_title("(a) Layer schedule", fontsize=7, pad=2)
    b.set_xlim(0, 16)
    b.set_xticks([0, 4, 8, 12, 16])
    b.set_xlabel("Hardened PEs $K$", labelpad=1)
    b.set_title("(b) TMR of the critical PEs", fontsize=7, pad=2)
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=5.6,
               frameon=False, handlelength=1.4, columnspacing=0.9)
    fig.savefig(path)
    plt.close(fig)
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acefit32", nargs="+", required=True)
    ap.add_argument("--accw", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    m32 = load_maps(a.acefit32)
    mw = load_maps(sorted(Path(a.accw).glob("acefit_w_*")))
    rows = fig_layerfit(m32, mw, a.out / "fig_layerfit.pdf")
    pe = fig_pemap(a.accw, mw, REP, 3.5, a.out / "fig_pemap_rep.pdf")
    pts = fig_concentration(a.accw, a.out / "fig_concentration.pdf")
    print("network dataflow fit32_10s_e-6 fitW_10s_e-6 (sum of the layers, includes the load stratum)")
    for net, _ in NETS:
        for df in DFS:
            print(f"{net} {df} {layer_vals(m32[f'{net}_{df}'])[1].sum():.5g} {layer_vals(mw[f'{net}_{df}'])[1].sum():.5g}")
    print("selected network dataflow critical_layer share_pct fitW_10s_e-6")
    for net, df, c, share, tot in rows:
        print(f"sel {net} {df} {c} {100 * share:.2f} {tot:.5g}")
    print("pemap map sum_e-6 max_e-6")
    for m, s, mx in pe:
        print(f"pe {m} {s:.5g} {mx:.4g}")
    print("concentration network dataflow removed_at10 removed_at25 removed_K5 (percent)")
    for p in pts:
        print("conc", *p)


if __name__ == "__main__":
    main()
