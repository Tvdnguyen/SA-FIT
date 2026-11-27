"""Fig. pemap (two panels) and Fig. concentration with the FIT of the K PEs read on the half of the sample that did not rank them."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

import figs_rate as fr

accw, cf, out = sys.argv[1:4]
Path(out).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6})
mw = fr.load_maps(sorted(Path(accw).glob("acefit_w_*")))
print(fr.fig_pemap(accw, mw, fr.REP, 3.5, Path(out) / "fig_pemap_rep.pdf"))
for p in fr.fig_concentration(accw, Path(out) / "fig_concentration.pdf", cf):
    print("conc", *p)
