"""Write one bus program of several back-to-back passes for the netlist check.

The same program runs on the RTL (iverilog) and on the post-route functional
netlist (xsim); the two read-back files must be identical word for word.
Passes alternate between no upset and one random single-bit upset.

python make_check_program.py --df WS --pe 8 --length 64 --passes 20 --seed 1 --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import fv_pack as fp


def _stimulus(df: str, pe: int, length: int, rng: np.random.Generator):
    if df == "WS":
        shapes = ((length, pe), (pe, pe))
    elif df == "IS":
        shapes = ((pe, pe), (pe, length))
    else:
        shapes = ((pe, length), (length, pe))
    out = []
    for s in shapes:
        v = rng.integers(1, 128, size=s) * rng.choice([-1, 1], size=s)
        out.append(v.astype(np.int8))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--df", required=True, choices=["WS", "IS", "OS"])
    ap.add_argument("--pe", type=int, required=True)
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--acc-bits", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fp.set_acc_bits(a.acc_bits)

    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    ops, log = [], []
    last = fp.n_compute(a.pe, a.pe, a.length) + 1
    for i in range(a.passes):
        A, B = _stimulus(a.df, a.pe, a.length, rng)
        up = None
        if i % 2:
            reg = int(rng.integers(0, 3))
            up = fp.Upset(pe_r=int(rng.integers(0, a.pe)), pe_c=int(rng.integers(0, a.pe)), reg=reg,
                          bit=int(rng.integers(0, fp.REG_BITS[reg])), cycle=int(rng.integers(2, last + 1)))
        ops += fp.program(a.df, A, B, a.pe, a.pe, up)
        log.append(None if up is None else up.__dict__)
    fp.write_program_file(a.out / "fv_prog.txt", ops)
    (a.out / "passes.json").write_text(json.dumps({"df": a.df, "pe": a.pe, "length": a.length,
                                                   "seed": a.seed, "upsets": log}, indent=1))
    print(f"{len(ops)} operations, {a.passes} passes")


if __name__ == "__main__":
    main()
