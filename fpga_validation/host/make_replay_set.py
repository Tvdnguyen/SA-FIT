"""Replay set of one map for the board, drawn from the exact evaluation's samples (run on Speed).

Two strata of ACE register-cycles of the main population (the load-interval
stratum is excluded: the board injector, like the RTL injector, acts at clock
edges):
  stratum 1  the INT8 judge says at least one bit fails; the replayed bit is a
             failing bit, drawn uniformly among them
  stratum 0  the INT8 judge says no bit fails; the replayed bit is drawn
             uniformly over the register width
expected_fail is 1 for stratum 1 and 0 for stratum 0. Samples are drawn
uniformly within each stratum over all layers of the map.

python make_replay_set.py --acepop8 <run8 root>/<model>_<DF>/acepop8 --n 150 --seed 1 --out replay_<model>_<DF>_PE8.npz
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

WIDTH = {0: 8, 1: 8, 2: 32}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acepop8", type=Path, required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    cols = {k: [] for k in ("layer", "p", "k", "r", "c", "reg", "image", "fail")}
    for f in sorted(a.acepop8.glob("L*_b*.npz")):
        layer = int(re.match(r"L(\d+)_b", f.name).group(1))
        z = np.load(f)
        n = len(z["p"])
        cols["layer"].append(np.full(n, layer))
        for k in ("p", "k", "r", "c", "reg", "image"):
            cols[k].append(np.asarray(z[k]).astype(np.int64))
        cols["fail"].append(np.asarray(z["fail_exact"]).astype(np.uint64))
    if not cols["p"]:
        raise SystemExit(f"no acepop8 blocks under {a.acepop8}")
    d = {k: np.concatenate(v) for k, v in cols.items()}
    rng = np.random.default_rng(a.seed)

    picks, strata, bits = [], [], []
    for stratum in (1, 0):
        idx = np.flatnonzero((d["fail"] != 0) if stratum else (d["fail"] == 0))
        take = rng.choice(idx, size=min(a.n, len(idx)), replace=False)
        for i in take:
            w = WIDTH[int(d["reg"][i])]
            mask = int(d["fail"][i])
            if stratum:
                failing = [b for b in range(w) if (mask >> b) & 1]
                b = int(rng.choice(failing))
            else:
                b = int(rng.integers(0, w))
            picks.append(i)
            strata.append(stratum)
            bits.append(b)
    picks = np.asarray(picks)
    out = {k: d[k][picks] for k in ("layer", "p", "k", "r", "c", "reg", "image")}
    out.update(bit=np.asarray(bits), stratum=np.asarray(strata), expected_fail=np.asarray(strata),
               fail_mask=d["fail"][picks])
    np.savez(a.out, **out)
    print(f"{len(picks)} samples: {sum(strata)} failing, {len(strata) - sum(strata)} safe "
          f"(of {int((d['fail'] != 0).sum())} failing and {int((d['fail'] == 0).sum())} safe samples)")


if __name__ == "__main__":
    main()
