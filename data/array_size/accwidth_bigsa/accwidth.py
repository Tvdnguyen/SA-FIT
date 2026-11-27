"""Accumulator sized to its bound: the Stage 2 population of the array whose accumulator has W bits.

An accumulator that sums at most n INT8 products never leaves [-n 2^14, n 2^14], so W = 16 + ceil(log2 n)
bits hold every value (WS: n = R, IS: n = C, OS: n = the K tile of the pass); this array uses W = 19 under
WS and IS and W = 22 under OS. With W bits, the registers above W no longer exist, and the rest of the
accumulation adds modulo 2^W, so a flip of bit b < W that changes the latched value by d moves the pass
output G to wrapW(G + d) instead of wrap32(G + d).

  run   one acepop8 block (the arguments of its run8 in phase2.seuline.acepop, plus --root, --pop-out):
        same draw, same images, same INT8 judge. For an accumulator sample, each bit b < W whose output
        change equals the 32-bit one keeps the verdict of Stage 2; the other bits (always the new sign
        bit W - 1) are judged again. Operand samples keep their verdicts. As a check of the set-up, bit
        W - 1 is also judged with its 32-bit change and compared with the stored verdict.
  gate  one acegate8 block: under OS the held register is the accumulator, cleared at the load edge, and
        the bits are re-judged in the same way; under WS and IS the held operand keeps its verdicts.

Both write the block, with fail_exact replaced by the W-bit verdicts and the 32-bit ones kept as
fail_exact32, under --pop-out/<root name>/<map>/{acepop8,acegate8}/, so that acefit, aceschedule and the
per-PE split run on the W-bit array unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

WIDTH_FOR = {"WS": 19, "IS": 19, "OS": 22}


def wrapw(x: int, w: int) -> int:
    h = 1 << (w - 1)
    return ((int(x) + h) % (2 * h)) - h


def flipw(v: int, bit: int, w: int) -> int:
    return wrapw((int(v) & ((1 << w) - 1)) ^ (1 << bit), w)


def need_width(df: str, R: int, C: int, T: int) -> int:
    n = R if df == "WS" else (C if df == "IS" else T)
    return 16 + max(0, math.ceil(math.log2(n)))


def _setup(a, gate: bool):
    from phase1.algorithm2.pass_resolver import PassMap
    from phase1.profiling.tmap import TMap
    from phase2.seuline.acepop import _tile_len, draw_ace, draw_gate

    R, C, l, df = a.pe_rows, a.pe_cols, int(a.target_layer), a.dataflow
    tdir = Path(a.tmap_root) / f"{a.model_name}_{df}_PE{R}x{C}"
    tmap = TMap.from_json(sorted(tdir.glob(f"L{l:02d}_*.json.gz"))[0])
    pm = PassMap.from_tmap_meta(tmap.meta, df, R, C)
    M, N = int(tmap.meta["gemm_M"]), int(tmap.meta["gemm_N"])
    if gate:
        S, _ = draw_gate(a.n, a.seed + 7919 * l, pm, M, N, R, C)
    else:
        S, _, _ = draw_ace(a.n, a.seed + 7919 * l, pm, M, N, R, C)
    sel = np.array_split(np.arange(a.n), a.blocks)[a.block]
    return pm, S, sel, need_width(df, R, C, _tile_len(pm))


def _write(a, sub: str, z, fail_w, rep):
    root = Path(a.root)
    mp = f"{a.model_name}_{a.dataflow}"
    tag = f"L{int(a.target_layer):02d}_b{a.block:03d}"
    out = Path(a.pop_out) / root.name / mp / sub
    out.mkdir(parents=True, exist_ok=True)
    d = {k: z[k] for k in z.files}
    d["fail_exact32"] = np.asarray(z["fail_exact"])
    d["fail_exact"] = fail_w.astype(np.uint32)
    d["acc_width"] = np.int64(rep["width"])
    np.savez_compressed(out / f"{tag}.npz", **d)
    (out / f"{tag}.accwidth.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


def run(a, gate: bool) -> int:
    from phase2.seuline.acepop import _setup8
    from phase2.seuline.fullpop import Golden, psum_cell
    from phase2.seuline.sasim import wrap32, xor32

    t0 = time.time()
    df, l = a.dataflow, int(a.target_layer)
    w = a.width or WIDTH_FOR[df]
    sub = "acegate8" if gate else "acepop8"
    z = np.load(Path(a.root) / f"{a.model_name}_{df}" / sub / f"L{l:02d}_b{a.block:03d}.npz")
    fail32 = np.asarray(z["fail_exact"]).astype(np.int64)
    pm, S, sel, need = _setup(a, gate)
    rep = {"map": f"{a.model_name}_{df}", "layer": l, "block": a.block, "seed": a.seed, "stratum": sub,
           "n": int(sel.size), "width": w, "width_needed": need}
    if need > w:
        raise AssertionError(f"layer {l} needs {need} bits, the array has {w}")
    keys = ("p", "r", "c") if gate else ("p", "k", "r", "c", "reg")
    for key in keys:
        if not np.array_equal(np.asarray(z[key]), S[key][sel]):
            raise AssertionError(f"block {a.block}: {key} differs from the stored samples")
    if gate and df != "OS":
        rep.update(judged=0, overflow=0, check_points=0, check_disagree=0, seconds=round(time.time() - t0, 1))
        _write(a, sub, z, fail32, rep)
        return 0
    ctx, J, lay, _t = _setup8(a, S["u_img"][sel], sel.size)
    if not np.array_equal(np.asarray(ctx["img"]), np.asarray(z["image"])):
        raise AssertionError("image draw differs from the stored samples")
    gold = Golden(lay)
    n = sel.size
    keep = fail32.copy() if not gate else np.zeros(n, np.int64)
    overflow = judged = 0
    mask_w = (1 << w) - 1
    for q in range(n):
        if not gate and int(S["reg"][sel][q]) != 2:
            continue
        keep[q] = 0
        il = int(ctx["local"][q])
        p, r, c = (int(S[x][sel][q]) for x in ("p", "r", "c"))
        _a, _b, g, off, Mv = lay.tile(il, p)
        if gate:
            cell = (r, c)
            v = 0
            G = int(g[cell])
        else:
            k = int(S["k"][sel][q])
            v = int(gold.trace(il, p)[k, 2, r, c])
            Tt = g.shape[0] if df == "WS" else (g.shape[1] if df == "IS" else 0)
            cell = psum_cell(df, k, r, c, Tt)
            if cell is None:
                continue
            G = int(g[cell])
        h = 1 << (w - 1)
        if not (-h <= v < h and -h <= G < h):
            overflow += 1
        for bit in range(w):
            if gate:
                d32 = int(wrap32(G + (1 << bit))) - G
                dw = wrapw(G + (1 << bit), w) - G
            else:
                se = 1 if int(xor32(v, 1 << bit)) - v > 0 else -1
                d32 = int(wrap32(G + se * (1 << bit))) - G
                dw = wrapw(G + (flipw(v, bit, w) - wrapw(v, w)), w) - G
            if bit < w - 1 and dw == d32:
                keep[q] |= ((int(fail32[q]) >> bit) & 1) << bit
                continue
            dd = np.zeros_like(g)
            dd[cell] = dw
            cells, dv = lay.cells(dd, off, Mv)
            if cells.size:
                J.add((q, 1, bit), il, cells, dv)
                judged += 1
        bit = w - 1
        if gate:
            d32 = int(wrap32(G + (1 << bit))) - G
        else:
            se = 1 if int(xor32(v, 1 << bit)) - v > 0 else -1
            d32 = int(wrap32(G + se * (1 << bit))) - G
        dd = np.zeros_like(g)
        dd[cell] = d32
        cells, dv = lay.cells(dd, off, Mv)
        if cells.size:
            J.add((q, 0, bit), il, cells, dv)
    J.flush()
    cpts = cdis = 0
    for (q, kind, bit), f8, _ff in J.out:
        if kind == 1:
            if f8:
                keep[q] |= 1 << bit
        else:
            cpts += 1
            cdis += int(bool(f8) != bool((int(fail32[q]) >> bit) & 1))
    keep &= mask_w if gate else np.where(np.asarray(z["reg"]) == 2, mask_w, 0xFF)
    rep.update(judged=judged, overflow=overflow, check_points=cpts, check_disagree=cdis,
               seconds=round(time.time() - t0, 1))
    _write(a, sub, z, keep, rep)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["run", "gate"])
    for x in ("--model-name", "--dataflow", "--model-module", "--dataset", "--dataset-name", "--calib",
              "--tmap-root", "--root", "--pop-out"):
        p.add_argument(x, required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--target-layer", type=int, default=0)
    p.add_argument("--n", type=int, default=16500)
    p.add_argument("--seed", type=int, default=20261022)
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--blocks", type=int, default=1)
    p.add_argument("--pe-rows", type=int, default=8)
    p.add_argument("--pe-cols", type=int, default=8)
    p.add_argument("--width", type=int, default=None, help="accumulator width W; default the 8x8 widths of WIDTH_FOR")
    p.add_argument("--rails", choices=["a", "calib"], default="a")
    p.add_argument("--pool-rails", default=None)
    p.add_argument("--points-chunk", type=int, default=512)
    p.add_argument("--avgpool-rail", choices=["consumer", "input"], default="consumer")
    p.add_argument("--avgpool-range", type=float, default=None)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--no-f2", action="store_true")
    p.add_argument("--any-value", action="store_true")
    a = p.parse_args(argv)
    return run(a, a.mode == "gate")


if __name__ == "__main__":
    raise SystemExit(main())
