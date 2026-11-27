"""Single-bit and any-value upsets on the ACE register-cycles of a layer.

A register-cycle (pass, compute edge ``k``, PE, register) is ACE when a change of the
value the register holds at that edge reaches a valid output of the layer under the
dataflow's schedule, whatever the data (the rule of AVF analysis). The schedule of
``sasim`` (bit-exact with the RTL) gives it in closed form, ``ace_mask``: with
``s = k - r - c`` the stream index a PE handles at edge ``k``,

  WS  input (forwarded right)    output (s, c') for c' > c,      s in the tile
      weight (held, used from k)  outputs (s', c) for s' >= s
      partial sum (passed down)   output (s, c)
  IS  input (held, used from k)   outputs (r, j') for j' >= s
      weight (forwarded down)     outputs (r', s) for r' > r,     s in the tile
      partial sum (passed right)  output (r, s)
  OS  input (forwarded right)     outputs (r, c') for c' > c,     s in the tile
      weight (forwarded down)     outputs (r', c) for r' > r,     s in the tile
      partial sum (held)          output (r, c)

an output being valid when it lies on the layer (``m < M``, ``n < N`` after the tile
offset). ``tests/seuline/test_acepop.py`` checks the closed form against ``sasim``
flipping every register-cycle of all-ones tiles.

``run`` draws register-cycles uniformly from the layer's ACE set (pass in proportion to
its ACE count, then uniformly inside it), records whether the library holds each one
(``events.live_member``), and judges, exactly and by F2 with the rails: every
single-bit upset (an operand at its 8 bits with the sign of its value, the accumulator
at its 32 bits with the sign of the latched MAC, and at both signs for comparison with
the library enumeration) and, with ``--any-value``, every value the register can take
(an operand's 255 other values; an accumulator's 256 values on the rails' INT8 grid,
or the two unbounded ends on the output layer). A failing flip outside the ACE set is
impossible and ends the run with exit 3.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
import types
from pathlib import Path

import numpy as np

from phase2.seuline.events import Layer, _margins, _setup, live_member
from phase2.seuline.fullpop import Golden, judge_sample
from phase2.seuline.sasim import xor8

WIDTH = (8, 8, 32)


def _tile_len(pm) -> int:
    return {"WS": pm.m_chunk_size, "IS": pm.n_chunk_size, "OS": pm.k_chunk_size}[pm.dataflow]


def ace_mask(df: str, T: int, R: int, C: int, vrow: int, vcol: int) -> np.ndarray:
    """ACE register-cycles of one pass as a boolean array ``(n_edges, 3, R, C)``.

    ``vrow`` / ``vcol`` are how many rows / columns of the pass's output tile lie on the
    layer (the rest is padding).
    """
    ne = T + R + C - 2
    k = np.arange(ne)[:, None, None]
    r = np.arange(R)[None, :, None]
    c = np.arange(C)[None, None, :]
    s = k - r - c
    ins = (s >= 0) & (s < T)
    out = np.zeros((ne, 3, R, C), bool)
    if df == "WS":                                   # out tile (T, C): rows s, cols c
        rowok = ins & (s < vrow)
        right = (np.minimum(vcol, C) - 1) > c        # some c' > c with c' < vcol
        out[:, 0] = rowok & right
        first = np.maximum(s, 0)                     # held weight: rows s' >= max(s, 0)
        out[:, 1] = (first < np.minimum(T, vrow)) & (c < vcol)
        out[:, 2] = rowok & (c < vcol)
    elif df == "IS":                                 # out tile (R, T): rows r, cols s
        colok = ins & (s < vcol)
        first = np.maximum(s, 0)
        out[:, 0] = (first < np.minimum(T, vcol)) & (r < vrow)
        down = (np.minimum(vrow, R) - 1) > r
        out[:, 1] = colok & down
        out[:, 2] = colok & (r < vrow)
    elif df == "OS":                                 # out tile (R, C)
        right = (np.minimum(vcol, C) - 1) > c
        down = (np.minimum(vrow, R) - 1) > r
        out[:, 0] = ins & (r < vrow) & right
        out[:, 1] = ins & (c < vcol) & down
        out[:, 2] = (r < vrow) & (c < vcol) & np.ones_like(ins)
    else:
        raise ValueError(f"unknown dataflow {df!r}")
    return out


def pass_signatures(pm, M: int, N: int, R: int, C: int):
    """Per pass: ``(vrow, vcol)`` of its output tile on the layer."""
    from phase1.algorithm2.pass_resolver import PassCoords

    T = _tile_len(pm)
    rows_t, cols_t = {"WS": (T, C), "IS": (R, T), "OS": (R, C)}[pm.dataflow]
    sig = []
    for p in range(pm.n_passes):
        m, k, n = pm._unpack_pass_idx(p)
        mo, no = pm.tile_offset(PassCoords(pass_idx=p, m_chunk_idx=m, k_tile=k, n_tile=n, local_cycle=0))
        sig.append((int(np.clip(M - mo, 0, rows_t)), int(np.clip(N - no, 0, cols_t))))
    return sig


def draw_ace(n: int, seed: int, pm, M: int, N: int, R: int, C: int):
    """``n`` register-cycles uniform over the ACE set, and the ACE count per register."""
    T = _tile_len(pm)
    sig = pass_signatures(pm, M, N, R, C)
    masks = {s: ace_mask(pm.dataflow, T, R, C, *s) for s in set(sig)}
    counts = np.array([masks[s].sum() for s in sig], np.float64)
    per_reg = sum(masks[s].sum(axis=(0, 2, 3)) for s in sig)
    rng = np.random.default_rng([int(seed), 5])
    ps = rng.choice(pm.n_passes, size=n, p=counts / counts.sum())
    out = {"p": ps, "k": np.zeros(n, np.int64), "reg": np.zeros(n, np.int64), "r": np.zeros(n, np.int64),
           "c": np.zeros(n, np.int64)}
    flat = {s: np.flatnonzero(masks[s].ravel()) for s in masks}
    shape = masks[sig[0]].shape
    for i, p in enumerate(ps):
        idx = flat[sig[p]][int(rng.integers(0, flat[sig[p]].size))]
        k, reg, r, c = np.unravel_index(idx, shape)
        out["k"][i], out["reg"][i], out["r"][i], out["c"][i] = k, reg, r, c
    out["u_img"] = rng.random(n)
    return out, per_reg.astype(np.int64), int(T + R + C - 2)


HELD = {"WS": 1, "IS": 0, "OS": 2}


def gate_mask(df: str, T: int, R: int, C: int, vrow: int, vcol: int) -> np.ndarray:
    """Held registers ``(R, C)`` whose value in the load / clear cycle reaches a valid output.

    The posedge before the first compute edge (``cycle_idx`` 1) loads the stationary
    operand (WS weight, IS input) or clears the accumulator (OS), and the register keeps
    that value until its first use. An upset in that cycle therefore acts as a different
    loaded value, or as an accumulation that starts at 2^b instead of 0. The injector
    loads or clears the register at that edge and ignores its mask, so these
    register-cycles lie outside ``ace_mask`` and form a stratum of their own.
    """
    r = np.arange(R)[:, None]
    c = np.arange(C)[None, :]
    full = np.ones((R, C), bool)
    if df == "WS":
        return full & (c < vcol) & (min(T, vrow) > 0)
    if df == "IS":
        return full & (r < vrow) & (min(T, vcol) > 0)
    if df == "OS":
        return full & (r < vrow) & (c < vcol)
    raise ValueError(f"unknown dataflow {df!r}")


def draw_gate(n: int, seed: int, pm, M: int, N: int, R: int, C: int):
    """``n`` load / clear register-cycles uniform over the layer, and how many there are."""
    T = _tile_len(pm)
    sig = pass_signatures(pm, M, N, R, C)
    masks = {s: gate_mask(pm.dataflow, T, R, C, *s) for s in set(sig)}
    counts = np.array([masks[s].sum() for s in sig], np.float64)
    rng = np.random.default_rng([int(seed), 11])
    ps = rng.choice(pm.n_passes, size=n, p=counts / counts.sum())
    flat = {s: np.flatnonzero(masks[s].ravel()) for s in masks}
    r = np.zeros(n, np.int64)
    c = np.zeros(n, np.int64)
    for i, p in enumerate(ps):
        r[i], c[i] = divmod(int(flat[sig[p]][int(rng.integers(0, flat[sig[p]].size))]), C)
    return {"p": ps, "r": r, "c": c, "u_img": rng.random(n)}, int(counts.sum())


def gate_change(df: str, a: np.ndarray, b: np.ndarray, g: np.ndarray, R: int, C: int, r: int, c: int,
                bit: int) -> np.ndarray:
    """Output-tile change of flipping ``bit`` of PE(r,c)'s held register in the load / clear cycle."""
    from phase2.seuline.sasim import simulate, wrap32

    if df == "OS":
        d = np.zeros_like(g)
        d[r, c] = int(wrap32(int(g[r, c]) + (1 << bit))) - int(g[r, c])
        return d
    a2, b2 = a.copy(), b.copy()
    if df == "WS":
        b2[r, c] = int(xor8(b[r, c], 1 << bit))
    else:
        a2[r, c] = int(xor8(a[r, c], 1 << bit))
    return simulate(df, a2, b2, R, C) - g


def any_value_points(lay: Layer, gold: Golden, ctx, img_local: int, img: int, p: int, k: int, r: int, c: int,
                     reg: int):
    """Every other value of the register at that edge, as ``(cells, INT change)`` points."""
    from phase2.seuline.fullpop import psum_cell

    a, b, g, off, M = lay.tile(img, p)
    tr = gold.trace(img, p)
    v = int(tr[k, reg, r, c])
    pts = []
    if reg == 2:
        T = g.shape[0] if lay.df == "WS" else (g.shape[1] if lay.df == "IS" else 0)
        cell = psum_cell(lay.df, k, r, c, T)
        if cell is None:
            return pts
        d = np.zeros_like(g)
        d[cell] = 1
        cells, _ = lay.cells(d, off, M)
        if not cells.size:
            return pts
        z0 = float(ctx["z_img"][img_local, int(cells[0])])
        unit = ctx["unit"]
        if ctx["lo"] is None:
            for s in (-1.0, 1.0):
                pts.append((cells, np.array([s * 2.0 ** 40])))
        else:
            hi = ctx["hi"]
            for q in range(-128, 128):
                pts.append((cells, np.array([(q * hi / 127.0 - z0) / unit])))
        return pts
    from phase2.seuline.fullpop import _strike
    from phase2.seuline.sasim import Event, simulate

    d0 = simulate(lay.df, a, b, lay.R, lay.C, Event(k + 2, (_strike(reg, r, c, 1),))) - g
    U = d0 // (int(xor8(v, 1)) - v)
    cu, du = lay.cells(U, off, M)
    if not cu.size:
        return pts
    for vp in range(-128, 128):
        if vp != v:
            pts.append((cu, (vp - v) * du))
    return pts


def run(args) -> int:
    from phase1.algorithm2.pass_resolver import PassMap
    from phase1.profiling.tmap import TMap

    t0 = time.time()
    R, C = args.pe_rows, args.pe_cols
    l = int(args.target_layer)
    tdir = Path(args.tmap_root) / f"{args.model_name}_{args.dataflow}_PE{R}x{C}"
    tmap = TMap.from_json(sorted(tdir.glob(f"L{l:02d}_*.json.gz"))[0])
    pm = PassMap.from_tmap_meta(tmap.meta, args.dataflow, R, C)
    M, N = int(tmap.meta["gemm_M"]), int(tmap.meta["gemm_N"])
    S, per_reg, n_edges = draw_ace(args.n, args.seed + 7919 * l, pm, M, N, R, C)
    sel = np.array_split(np.arange(args.n), args.blocks)[args.block]
    ctx = _setup(types.SimpleNamespace(**{**vars(args), "kind": "acepop"}), S["u_img"][sel])
    t_setup = time.time() - t0
    lay = Layer(ctx["ld"], ctx["pm"], R, C, args.dataflow)
    gold = Golden(lay)
    n = sel.size
    lib = np.zeros(n, bool)
    ace_sim = np.zeros(n, bool)
    lin = np.ones(n, bool)
    fexact = np.zeros(n, np.int64)
    fplus = np.zeros(n, np.int64)
    fminus = np.zeros(n, np.int64)
    anyn = np.zeros(n, np.int32)
    for q in range(n):
        img = int(ctx["img"][q])
        il = int(ctx["local"][q])
        i = int(sel[q])
        p, k, r, c, reg = int(S["p"][i]), int(S["k"][i]), int(S["r"][i]), int(S["c"][i]), int(S["reg"][i])
        lib[q] = live_member(ctx["tmap"], ctx["pm"], r, c, reg, p, k + 2)
        pts, meta = judge_sample(lay, gold, il, p, k, r, c, reg)
        ace_sim[q], lin[q] = meta["ace"], meta["linear"]
        live = [(il, pt[3], pt[4]) for pt in pts if pt[3].size]
        if live:
            m = _margins(ctx, live, args.points_chunk)
            j = 0
            for (kind, bit, sign, cells, _dv) in pts:
                if not cells.size:
                    continue
                if m[j] < 0:
                    if kind == 0:
                        fexact[q] |= 1 << bit
                    if reg == 2:
                        if sign > 0:
                            fplus[q] |= 1 << bit
                        else:
                            fminus[q] |= 1 << bit
                j += 1
        if args.any_value:
            av = any_value_points(lay, gold, ctx, il, il, p, k, r, c, reg)
            if av:
                ma = _margins(ctx, [(il, cc, dd) for cc, dd in av], args.points_chunk)
                anyn[q] = int((ma < 0).sum())
    out = Path(args.output) / "acepop"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"L{l:02d}_b{args.block:03d}"
    np.savez_compressed(out / f"{tag}.npz", sample=sel, image=ctx["img"], p=S["p"][sel], k=S["k"][sel],
                        r=S["r"][sel], c=S["c"][sel], reg=S["reg"][sel], lib=lib, ace_sim=ace_sim, linear=lin,
                        fail_exact=fexact.astype(np.uint32), fail_plus=fplus.astype(np.uint32),
                        fail_minus=fminus.astype(np.uint32), any_nfail=anyn, any_value=bool(args.any_value),
                        n_ace_per_register=per_reg, n_passes=pm.n_passes, n_edges=n_edges, pe_rows=R, pe_cols=C)
    rep = {"layer": l, "block": args.block, "samples": int(n), "lib": int(lib.sum()),
           "not_ace_by_simulation": int((~ace_sim).sum()), "nonlinear": int((~lin).sum()),
           "failing_exact": int((fexact != 0).sum()), "failing_any": int((anyn > 0).sum()),
           "operand_bit_fail_not_any": int(((S["reg"][sel] != 2) & (fexact != 0) & (anyn == 0)).sum())
           if args.any_value else 0, "seconds": round(time.time() - t0, 1), "setup_seconds": round(t_setup, 1)}
    (out / f"{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    # The closed-form ACE set and the replay must agree on every drawn register-cycle,
    # and a failing single-bit value of an operand is one of its any-value points.
    return 3 if rep["not_ace_by_simulation"] or rep["operand_bit_fail_not_any"] else 0


def gate(args) -> int:
    """Every single-bit upset of the held register in the load / clear cycle, on uniform draws."""
    from phase1.algorithm2.pass_resolver import PassMap
    from phase1.profiling.tmap import TMap

    t0 = time.time()
    R, C = args.pe_rows, args.pe_cols
    l = int(args.target_layer)
    df = args.dataflow
    tdir = Path(args.tmap_root) / f"{args.model_name}_{df}_PE{R}x{C}"
    tmap = TMap.from_json(sorted(tdir.glob(f"L{l:02d}_*.json.gz"))[0])
    pm = PassMap.from_tmap_meta(tmap.meta, df, R, C)
    M, N = int(tmap.meta["gemm_M"]), int(tmap.meta["gemm_N"])
    S, n_gate = draw_gate(args.n, args.seed + 7919 * l, pm, M, N, R, C)
    sel = np.array_split(np.arange(args.n), args.blocks)[args.block]
    ctx = _setup(types.SimpleNamespace(**{**vars(args), "kind": "acegate"}), S["u_img"][sel])
    t_setup = time.time() - t0
    lay = Layer(ctx["ld"], ctx["pm"], R, C, df)
    n = sel.size
    fexact = np.zeros(n, np.int64)
    width = WIDTH[HELD[df]]
    for q in range(n):
        il = int(ctx["local"][q])
        i = int(sel[q])
        a, b, g, off, Mt = lay.tile(il, int(S["p"][i]))
        pts = []
        for bit in range(width):
            cells, dv = lay.cells(gate_change(df, a, b, g, R, C, int(S["r"][i]), int(S["c"][i]), bit), off, Mt)
            if cells.size:
                pts.append((bit, cells, dv))
        if pts:
            m = _margins(ctx, [(il, cells, dv) for _b, cells, dv in pts], args.points_chunk)
            for (bit, _cells, _dv), mj in zip(pts, m):
                if mj < 0:
                    fexact[q] |= 1 << bit
    out = Path(args.output) / "acegate"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"L{l:02d}_b{args.block:03d}"
    np.savez_compressed(out / f"{tag}.npz", sample=sel, image=ctx["img"], p=S["p"][sel], r=S["r"][sel],
                        c=S["c"][sel], fail_exact=fexact.astype(np.uint32), n_gate=n_gate,
                        held_register=HELD[df], n_passes=pm.n_passes, pe_rows=R, pe_cols=C)
    rep = {"layer": l, "block": args.block, "samples": int(n), "n_gate": n_gate, "held_register": HELD[df],
           "failing_exact": int((fexact != 0).sum()), "seconds": round(time.time() - t0, 1),
           "setup_seconds": round(t_setup, 1)}
    (out / f"{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    return 0


def _setup8(args, u, n: int):
    """The integer network as judge: the chain of ``rtlsfi`` (twin_gap) with its fault-free prefix per image
    computed once, the layer on the chain's INT8 operands, and the images."""
    from phase2.seuline.rtlsfi import Chain, Int8Judge, _setup_images

    ctx, twin, X, _y = _setup_images(args, u)
    calib = json.loads(Path(args.calib).read_text())
    l = int(args.target_layer)
    chain = Chain(twin, calib, l, X, args.avgpool_rail, args.avgpool_range)
    t_setup = time.time()
    J = Int8Judge(chain, X, None if args.no_f2 else ctx, args.points_chunk, args.batch)
    xq = J.xin.numpy()
    if np.abs(xq).max() > 128:
        raise AssertionError("chain operand outside INT8")
    ld8 = types.SimpleNamespace(xq=xq.astype(np.int8), wq=chain.wq, geom=ctx["ld"].geom)
    lay = Layer(ld8, ctx["pm"], args.pe_rows, args.pe_cols, args.dataflow)
    A0, _B0, _G0 = chain.gemm_operands(J.xin[0:1], J.zraw[0:1])
    if not np.array_equal(lay.A(0), A0):
        raise AssertionError("Layer im2col of the chain operands differs from the chain's own GEMM operands")
    return ctx, J, lay, t_setup


def _bits(J, n: int):
    """Failing-bit masks of the samples from the judge's verdicts on keys (sample, bit)."""
    f8 = np.zeros(n, np.int64)
    ff = np.zeros(n, np.int64)
    for (q, bit), a, b in J.out:
        if a:
            f8[q] |= 1 << bit
        if b:
            ff[q] |= 1 << bit
    return f8, ff


def run8(args) -> int:
    """``run`` judged on the integer network: chained INT8 operands, the chain's class, F2 kept beside it."""
    from phase1.algorithm2.pass_resolver import PassMap
    from phase1.profiling.tmap import TMap

    t0 = time.time()
    R, C = args.pe_rows, args.pe_cols
    l = int(args.target_layer)
    tdir = Path(args.tmap_root) / f"{args.model_name}_{args.dataflow}_PE{R}x{C}"
    tmap = TMap.from_json(sorted(tdir.glob(f"L{l:02d}_*.json.gz"))[0])
    pm = PassMap.from_tmap_meta(tmap.meta, args.dataflow, R, C)
    M, N = int(tmap.meta["gemm_M"]), int(tmap.meta["gemm_N"])
    S, per_reg, n_edges = draw_ace(args.n, args.seed + 7919 * l, pm, M, N, R, C)
    sel = np.array_split(np.arange(args.n), args.blocks)[args.block]
    ctx, J, lay, t_mark = _setup8(args, S["u_img"][sel], sel.size)
    t_setup = t_mark - t0
    gold = Golden(lay)
    n = sel.size
    lib = np.zeros(n, bool)
    ace_sim = np.zeros(n, bool)
    lin = np.ones(n, bool)
    for q in range(n):
        il = int(ctx["local"][q])
        i = int(sel[q])
        p, k, r, c, reg = int(S["p"][i]), int(S["k"][i]), int(S["r"][i]), int(S["c"][i]), int(S["reg"][i])
        lib[q] = live_member(ctx["tmap"], ctx["pm"], r, c, reg, p, k + 2)
        pts, meta = judge_sample(lay, gold, il, p, k, r, c, reg)
        ace_sim[q], lin[q] = meta["ace"], meta["linear"]
        for (kind, bit, _sign, cells, dv) in pts:
            if kind == 0 and cells.size:
                J.add((q, bit), il, cells, dv)
    J.flush()
    f8, ff = _bits(J, n)
    out = Path(args.output) / "acepop8"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"L{l:02d}_b{args.block:03d}"
    np.savez_compressed(out / f"{tag}.npz", sample=sel, image=ctx["img"], p=S["p"][sel], k=S["k"][sel],
                        r=S["r"][sel], c=S["c"][sel], reg=S["reg"][sel], lib=lib, ace_sim=ace_sim, linear=lin,
                        fail_exact=f8.astype(np.uint32), fail_f2=ff.astype(np.uint32),
                        any_nfail=np.zeros(n, np.int32), n_ace_per_register=per_reg, n_passes=pm.n_passes,
                        n_edges=n_edges, pe_rows=R, pe_cols=C, judge="int8_chain")
    rep = {"layer": l, "block": args.block, "samples": int(n), "judge": "int8_chain",
           "not_ace_by_simulation": int((~ace_sim).sum()), "nonlinear": int((~lin).sum()),
           "failing_int8": int((f8 != 0).sum()), "failing_f2": int((ff != 0).sum()),
           "bits_int8_only": int(_pc(f8 & ~ff).sum()), "bits_f2_only": int(_pc(ff & ~f8).sum()),
           "f2_judged": not args.no_f2, "points_wrapped": J.n_wrapped, "seconds": round(time.time() - t0, 1),
           "setup_seconds": round(t_setup, 1)}
    (out / f"{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    return 3 if rep["not_ace_by_simulation"] else 0


def gate8(args) -> int:
    """``gate`` judged on the integer network (chained INT8 operands, the chain's class), F2 kept beside it."""
    from phase1.algorithm2.pass_resolver import PassMap
    from phase1.profiling.tmap import TMap

    t0 = time.time()
    R, C = args.pe_rows, args.pe_cols
    l = int(args.target_layer)
    df = args.dataflow
    tdir = Path(args.tmap_root) / f"{args.model_name}_{df}_PE{R}x{C}"
    tmap = TMap.from_json(sorted(tdir.glob(f"L{l:02d}_*.json.gz"))[0])
    pm = PassMap.from_tmap_meta(tmap.meta, df, R, C)
    M, N = int(tmap.meta["gemm_M"]), int(tmap.meta["gemm_N"])
    S, n_gate = draw_gate(args.n, args.seed + 7919 * l, pm, M, N, R, C)
    sel = np.array_split(np.arange(args.n), args.blocks)[args.block]
    ctx, J, lay, t_mark = _setup8(args, S["u_img"][sel], sel.size)
    t_setup = t_mark - t0
    n = sel.size
    for q in range(n):
        il = int(ctx["local"][q])
        i = int(sel[q])
        a, b, g, off, Mt = lay.tile(il, int(S["p"][i]))
        for bit in range(WIDTH[HELD[df]]):
            cells, dv = lay.cells(gate_change(df, a, b, g, R, C, int(S["r"][i]), int(S["c"][i]), bit), off, Mt)
            if cells.size:
                J.add((q, bit), il, cells, dv)
    J.flush()
    f8, ff = _bits(J, n)
    out = Path(args.output) / "acegate8"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"L{l:02d}_b{args.block:03d}"
    np.savez_compressed(out / f"{tag}.npz", sample=sel, image=ctx["img"], p=S["p"][sel], r=S["r"][sel],
                        c=S["c"][sel], fail_exact=f8.astype(np.uint32), fail_f2=ff.astype(np.uint32),
                        n_gate=n_gate, held_register=HELD[df], n_passes=pm.n_passes, pe_rows=R, pe_cols=C,
                        judge="int8_chain")
    rep = {"layer": l, "block": args.block, "samples": int(n), "n_gate": n_gate, "judge": "int8_chain",
           "failing_int8": int((f8 != 0).sum()), "failing_f2": int((ff != 0).sum()),
           "f2_judged": not args.no_f2, "points_wrapped": J.n_wrapped, "seconds": round(time.time() - t0, 1),
           "setup_seconds": round(t_setup, 1)}
    (out / f"{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    return 0


def _pc(x) -> np.ndarray:
    x = np.asarray(x, np.uint64)
    c = np.zeros(x.shape, np.int64)
    for b in range(32):
        c += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    return c


def summary(args) -> int:
    by: dict = {}
    for f in sorted(glob.glob(str(Path(args.output) / "acepop" / "L*_b*.npz"))):
        by.setdefault(int(Path(f).name[1:3]), []).append(np.load(f))
    names = ("input", "weight", "partial_sum")
    layers = []
    for l in sorted(by):
        zs = by[l]
        keys = ("sample", "reg", "lib", "fail_exact", "fail_plus", "fail_minus", "any_nfail", "linear")
        cat = {k: np.concatenate([z[k] for z in zs]) for k in keys}
        if np.unique(cat["sample"]).size != cat["sample"].size:
            raise ValueError(f"layer {l}: a sample appears in two blocks")
        n_ace = zs[0]["n_ace_per_register"]
        row = {"layer": l, "samples": int(cat["sample"].size), "n_ace": {nm: int(n_ace[i]) for i, nm in enumerate(names)},
               "nonlinear": int((~cat["linear"].astype(bool)).sum()), "registers": {}}
        for i, nm in enumerate(names):
            m = cat["reg"] == i
            if not m.any():
                continue
            lib = cat["lib"][m].astype(bool)
            fe = cat["fail_exact"][m].astype(np.int64)
            some = fe != 0
            pb = _pc(fe) / WIDTH[i]
            anyf = cat["any_nfail"][m] > 0
            r = {"rows": int(m.sum()), "share_lib_in_ace": float(lib.mean()),
                 "ur_ace": float(some.mean()), "ur_lib": float(some[lib].mean()) if lib.any() else 0.0,
                 "p_bit_ace": float(pb.mean()), "p_bit_lib": float(pb[lib].mean()) if lib.any() else 0.0,
                 "ur_any_ace": float(anyf.mean()), "ur_any_lib": float(anyf[lib].mean()) if lib.any() else 0.0,
                 "failing_outside_lib_share": float((some & ~lib).sum() / max(some.sum(), 1)),
                 "ur_msb_ace": float(((fe >> (WIDTH[i] - 1)) & 1).astype(bool).mean())}
            if i == 2:
                both = (cat["fail_plus"][m].astype(np.int64) | cat["fail_minus"][m].astype(np.int64)) != 0
                r["ur_ace_both_signs"] = float(both.mean())
                r["ur_lib_both_signs"] = float(both[lib].mean()) if lib.any() else 0.0
            row["registers"][nm] = r
        layers.append(row)
    rep = {"map": f"{args.model_name}_{args.dataflow}", "layers": layers}
    (Path(args.output) / "acepop_summary.json").write_text(json.dumps(rep, indent=1))
    for row in layers:
        print(json.dumps({k: v for k, v in row.items() if k != "registers"}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="phase2.seuline.acepop", description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["run", "gate", "run8", "gate8", "summary"])
    for a in ("--model-name", "--dataflow", "--model-module", "--dataset", "--dataset-name", "--calib",
              "--tmap-root", "--output"):
        p.add_argument(a, required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--target-layer", type=int, default=0)
    p.add_argument("--n", type=int, default=16500, help="ACE register-cycles per layer")
    p.add_argument("--seed", type=int, default=20261022)
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--blocks", type=int, default=1)
    p.add_argument("--pe-rows", type=int, default=8)
    p.add_argument("--pe-cols", type=int, default=8)
    p.add_argument("--rails", choices=["a"], default="a")
    p.add_argument("--pool-rails", default=None)
    p.add_argument("--any-value", action="store_true")
    p.add_argument("--points-chunk", type=int, default=512)
    p.add_argument("--avgpool-rail", choices=["consumer", "input"], default="consumer", help="run8/gate8: the chain's")
    p.add_argument("--avgpool-range", type=float, default=None)
    p.add_argument("--batch", type=int, default=256, help="run8/gate8: points judged per chain forward")
    p.add_argument("--no-f2", action="store_true", help="run8/gate8: the INT8 chain only, no F2 margin (timing)")
    args = p.parse_args(argv)
    return {"run": run, "gate": gate, "run8": run8, "gate8": gate8, "summary": summary}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
