"""Single-event multi-register upsets of the systolic-array datapath, judged exactly on a layer.

Two mechanisms, both read from the hardware:
  semt  a transient on a PE's streaming operand wire, captured at one edge by the
        forwarding register and, through the multiplier, by the accumulator (WS
        ``a_in``; IS ``w_in``; OS ``a_in`` or ``b_in``). The one unknown is the wire
        value; every value other than the clean one is judged (255 points).
        Anchors are the active edges of the layer's T_map, uniformly.
  mcu   a pair of flip-flops in one slice of the placed array (``pairs_l0`` of the
        Artix-7 placement), each flipping its own bit at one compute edge drawn
        uniformly over the layer's passes. One point: the accumulator flips act on
        the stored value the model computes, so their sign is exact.
Each event is replayed on the pass it falls in by ``sasim`` (bit-exact with the RTL
injector, Gate S); the change of the output tile is placed on the layer's
pre-activation cells (GEMM row ``m``, column ``n`` -> cell ``n*M + m``, batch 1), the
rails pin those cells, and F2 (SEULine's program, in its dtype) gives the margin.
For mcu each strike is also judged alone, so the failures that need both strikes,
and the events whose change is not the sum of the two single changes, are counted.

``acepop`` takes the set-up of a layer (``_setup``, ``Layer``), the margins on its INT8
chain (``_margins``) and the liveness of a register-cycle (``live_member``) from here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from phase2.seuline.sasim import Strike, simulate


def _tile_len(pm) -> int:
    return {"WS": pm.m_chunk_size, "IS": pm.n_chunk_size, "OS": pm.k_chunk_size}[pm.dataflow]


def sample_events(kind: str, n: int, seed: int, tmap, pm, R: int, C: int, pairs=None) -> list[dict]:
    """``n`` events of one layer, reproducible from ``seed`` alone (blocks slice the list)."""
    rng = np.random.default_rng([int(seed), 0 if kind == "semt" else 1])
    out = []
    if kind == "semt":
        pes, cyc = [], []
        for (r, c), cycles in sorted(tmap.active.items()):
            pes.extend([(r, c)] * len(cycles))
            cyc.extend(cycles)
        if not cyc:
            return out
        pes = np.asarray(pes, np.int64)
        cyc = np.asarray(cyc, np.int64)
        pick = rng.integers(0, cyc.size, size=n)
        wires = {"WS": [0], "IS": [1], "OS": [0, 1]}[pm.dataflow]
        for i in pick:
            co = pm.resolve(int(cyc[i]))
            w = wires[int(rng.integers(0, len(wires)))]
            out.append({"pass": co.pass_idx, "local": co.local_cycle, "pe": (int(pes[i, 0]), int(pes[i, 1])),
                        "wire": w, "u_img": float(rng.random())})
    elif kind == "mcu":
        if pairs is None or len(pairs) == 0:
            raise ValueError("mcu needs a pairs table")
        n_edges = _tile_len(pm) + R + C - 2
        for _ in range(n):
            pr = pairs[int(rng.integers(0, len(pairs)))]
            out.append({"pass": int(rng.integers(0, pm.n_passes)), "local": int(rng.integers(2, n_edges + 2)),
                        "pair": [int(x) for x in pr], "u_img": float(rng.random())})
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return out


# Registers that hold one value across edges (the rest are refreshed every edge).
HELD = {"WS": {1}, "IS": {0}, "OS": {2}}


def live_member(tmap, pm, r: int, c: int, reg: int, p: int, local: int) -> bool:
    """Whether register ``reg`` of PE(r,c) holds a value the layer still uses at the edge.

    The library's rule (phase-1 ``tasks.residency_cycles_for_pe``): a refreshed register
    is live at the PE's active edges; a held register is live at an edge if the PE
    has an active edge at or after it in the same pass.
    """
    lo = pm._prefix_sum[p]
    hi = pm._prefix_sum[p + 1]
    g = lo + local + 1
    act = tmap.active.get((r, c), [])
    if reg in HELD[pm.dataflow]:
        i = np.searchsorted(act, g, side="left")
        return bool(i < len(act) and act[i] <= hi)
    i = np.searchsorted(act, g, side="left")
    return bool(i < len(act) and act[i] == g)


def _strikes_of_pair(pr) -> tuple[Strike, Strike]:
    def one(r, c, reg, bit):
        m = [0, 0, 0]
        m[reg] = 1 << bit
        return Strike(r, c, m0=m[0], m1=m[1], m2=m[2])
    return one(*pr[:4]), one(*pr[4:])


def _merge(a: Strike, b: Strike) -> tuple:
    if (a.pe_r, a.pe_c) == (b.pe_r, b.pe_c):
        return (Strike(a.pe_r, a.pe_c, m0=a.m0 ^ b.m0, m1=a.m1 ^ b.m1, m2=a.m2 ^ b.m2),)
    return (a, b)


class Layer:
    """A, B of an image, the passes of the layer and the placement of a tile on its cells."""

    def __init__(self, ld, pm, R: int, C: int, df: str):
        self.ld, self.pm, self.R, self.C, self.df = ld, pm, R, C, df
        self.B = np.ascontiguousarray(np.asarray(ld.wq, np.int64).T)
        self.K, self.N = self.B.shape
        self._A = {}
        self._tiles = {}

    def A(self, img: int) -> np.ndarray:
        if img not in self._A:
            from phase1.conv2d import im2col

            ld = self.ld
            if ld.geom is None:
                a = np.asarray(ld.xq[img], np.int64).reshape(1, -1)
            else:
                _ci, kh, kw, sh, sw, ph, pw, dh, dw = ld.geom
                if (dh, dw) != (1, 1):
                    raise ValueError("dilated convolutions are not supported")
                x = np.asarray(ld.xq[img:img + 1], np.int8)
                a = np.ascontiguousarray(im2col(x, kh, kw, sh, sw, ph, pw).T).astype(np.int64)
            if a.shape[1] != self.K:
                raise AssertionError(f"im2col K {a.shape[1]} != weight K {self.K}")
            self._A[img] = a
        return self._A[img]

    def tile(self, img: int, p: int):
        """``(A_sub, B_sub, golden, (m_off, n_off))`` of pass ``p`` for image ``img``."""
        key = (img, p)
        if key not in self._tiles:
            from phase1.algorithm2.golden_cache import LayerData
            from phase1.algorithm2.pass_resolver import PassCoords

            A = self.A(img)
            M = A.shape[0]
            L = LayerData(model_name="", layer_idx=0, layer_name="", layer_type="", A=A.astype(np.int8),
                          B=self.B.astype(np.int8), M=M, K=self.K, N=self.N)
            m, k, n = self.pm._unpack_pass_idx(p)
            pm, R, C = self.pm, self.R, self.C
            if self.df == "WS":
                a, b = L.tile_for_pass_ws(m, k, n, R, C, pm.m_chunk_size)
            elif self.df == "IS":
                a, b = L.tile_for_pass_is(m, k, n, R, C, pm.n_chunk_size)
            else:
                a, b = L.tile_for_pass_os(m, n, k, R, C, pm.k_chunk_size)
            a = a.astype(np.int64)
            b = b.astype(np.int64)
            g = simulate(self.df, a, b, R, C)
            off = pm.tile_offset(PassCoords(pass_idx=p, m_chunk_idx=m, k_tile=k, n_tile=n, local_cycle=0))
            self._tiles[key] = (a, b, g, off, M)
            if len(self._tiles) > 4096:
                self._tiles.pop(next(iter(self._tiles)))
        return self._tiles[key]

    def cells(self, delta_tile: np.ndarray, off, M: int):
        """Layer cells and INT changes of the non-zero entries of a tile change."""
        i, j = np.nonzero(delta_tile)
        m = i + off[0]
        n = j + off[1]
        keep = (m < M) & (n < self.N)
        return (n[keep] * M + m[keep]).astype(np.int64), delta_tile[i[keep], j[keep]].astype(np.float64)

    def clean_wire(self, a, b, local: int, r: int, c: int, wire: int) -> int:
        s = local - 2 - r - c
        if self.df == "WS":
            return int(a[s, r]) if 0 <= s < a.shape[0] else 0
        if self.df == "IS":
            return int(b[c, s]) if 0 <= s < b.shape[1] else 0
        if wire == 0:
            return int(a[r, s]) if 0 <= s < a.shape[1] else 0
        return int(b[s, c]) if 0 <= s < b.shape[0] else 0


def _margins(ctx, points, chunk: int) -> np.ndarray:
    """Smallest logit margin of each point ``(image, cells, INT changes)``."""
    import torch

    prog, z_img, c_img, unit = ctx["prog"], ctx["z_img"], ctx["c_img"], ctx["unit"]
    dt = prog.dtype
    lo, hi = ctx["lo"], ctx["hi"]
    out = np.zeros(len(points))
    for a in range(0, len(points), chunk):
        part = points[a:a + chunk]
        im = torch.as_tensor([p[0] for p in part], dtype=torch.long)
        X = z_img[im].to(dt).clone()
        for q, (_img, cells, d) in enumerate(part):
            if cells.size == 0:
                continue
            ci = torch.as_tensor(cells, dtype=torch.long)
            v = X[q, ci] + torch.as_tensor(d * unit, dtype=dt)
            if lo is not None:
                v = v.clamp(lo, hi)
            X[q, ci] = v
        with torch.no_grad():
            L = prog.run(X.view((-1,) + tuple(ctx["shape"])), {s: c[im] for s, c in c_img.items()})
        y = torch.as_tensor(ctx["y"][im.numpy()], dtype=torch.long)
        own = L.gather(1, y[:, None])[:, 0]
        oth = L.clone()
        oth.scatter_(1, y[:, None], -float("inf"))
        out[a:a + chunk] = (own - oth.amax(1)).double().numpy()
    return out


def _setup(args, u_imgs):
    import torch

    from phase1.algorithm2.pass_resolver import PassMap
    from phase1.profiling.tmap import TMap
    from phase2.dataset import image_index, make_image_dataset
    from phase2.exact_operand import layer_data_for
    from phase2.float_twin import to_float_twin
    from phase2.model_io import load_model
    from phase2.seuline.fault_line import rails, unit
    from phase2.seuline.graph import build_program

    # One thread: with eight, the float64 chain of the keyword-spotting network gave another fault-free
    # class on 20 to 30 % of its inputs from run to run (PyTorch 2.3.1, CPU). Stage 2 parallelizes over blocks.
    torch.set_num_threads(1)
    calib = json.loads(Path(args.calib).read_text())
    l = int(args.target_layer)
    R, C = args.pe_rows, args.pe_cols
    tdir = Path(args.tmap_root) / f"{args.model_name}_{args.dataflow}_PE{R}x{C}"
    tpath = sorted(tdir.glob(f"L{l:02d}_*.json.gz"))
    if len(tpath) != 1:
        raise FileNotFoundError(f"no unique T_map for layer {l} under {tdir}")
    tmap = TMap.from_json(tpath[0])
    pm = PassMap.from_tmap_meta(tmap.meta, args.dataflow, R, C)

    raw = load_model(args.model_module, args.checkpoint)
    twin, _ = to_float_twin(raw)
    twin.eval()
    ds = make_image_dataset(args.dataset_name, args.dataset, split="test", device="cpu")
    ds.restrict_to_clean_correct(twin)
    idx = ds._indices
    n_img = len(idx)
    img = image_index(np.asarray(u_imgs), n_img)
    uimg, local = np.unique(img, return_inverse=True)
    X, y = [], []
    for i in uimg:
        x, lab = ds._ds[int(idx[i])]
        X.append(x)
        y.append(int(lab))
    X = torch.stack(X).float()
    y = np.asarray(y, np.int64)
    ld, _info = layer_data_for(twin, X, y, calib, l, torch.device("cpu"))
    prog = build_program(twin, l)
    pool_ranges = None
    if args.pool_rails:
        pool_ranges = json.loads(Path(args.pool_rails).read_text())["pool_input_range"]
    rl = rails(calib, l, args.rails, prog.consumers, prog.pool_on_path, pool_ranges)
    with torch.no_grad():
        z_img, c_img = prog.capture(X)
    z_img = z_img.reshape(z_img.shape[0], -1)
    return {"tmap": tmap, "pm": pm, "ld": ld, "prog": prog, "z_img": z_img, "c_img": c_img, "y": y,
            "local": local, "img": img, "n_img": n_img, "shape": tuple(ld.shape), "unit": unit(ld.AW),
            "lo": None if rl is None else float(rl[0]), "hi": None if rl is None else float(rl[1]), "R": R, "C": C}
