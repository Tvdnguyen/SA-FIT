"""The INT8 chain of a network and its verdict on a change of one layer, and the RTL run of a pass.

``Chain`` is the integer network of ``tools_local/twin_gap.py`` (every GEMM input rounded
to INT8 at its calibrated step, every GEMM sum but the last requantized and clamped to
INT8), with an INT change added to the sums of one layer. ``Int8Judge`` runs the
fault-free prefix of every image once and then, for each point, the requantizer of the
struck layer and the layers after it; a point fails when the chain's class differs from
its clean class. ``acepop`` (``run8``, ``gate8``) judges with this chain, and the board
export takes its golden values from it. ``layer_change`` puts the change of one pass's
output tile on the layer's INT32 sums (GEMM row m, column n -> cell n*M + m).

``Rtl`` runs the golden and the faulty pass on the RTL (``phase1.fault_mapping.mfault``,
``sa_<df>_mfault.v``) on the pass's INT8 operands, and ``draw_outer`` draws register-cycles
uniformly over everything a layer's run holds (reset, load / clear and every compute
edge); the tests use both to check the load / clear cycle against the RTL.
"""

from __future__ import annotations

import copy
import sys
import time
import types
from pathlib import Path

import numpy as np

WIDTH = (8, 8, 32)
HELD = {"WS": 1, "IS": 0, "OS": 2}


def draw_outer(n: int, seed: int, pass_cycles, R: int, C: int, s: int) -> dict:
    """``n`` register-cycles uniform over the layer's run and ``s`` bits each, from ``seed``."""
    rng = np.random.default_rng([int(seed), 13])
    pc = np.asarray(pass_cycles, np.float64)
    p = rng.choice(pc.size, size=n, p=pc / pc.sum())
    t = np.floor(rng.random(n) * pc[p]).astype(np.int64)
    reg = rng.integers(0, 3, n)
    out = {"p": p, "t": t, "reg": reg, "r": rng.integers(0, R, n), "c": rng.integers(0, C, n),
           "u_img": rng.random(n)}
    w = np.array(WIDTH)[reg]
    out["bits"] = np.floor(rng.random((n, s)) * w[:, None]).astype(np.int64)
    return out


class Chain:
    """The integer network of ``twin_gap.py`` (chained) with an INT change added to one layer's sum."""

    def __init__(self, twin32, calib: dict, target: int, X=None, avgpool_rail: str = "consumer",
                 avgpool_range: float | None = None):
        import torch
        from torch import nn

        from phase2.model_split import enumerate_sa_layers_general
        from phase2.seuline.graph import build_program

        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools_local"))
        from twin_gap import QMAX, avgpool_on_path, q

        twin = copy.deepcopy(twin32).double().eval()
        layers = enumerate_sa_layers_general(twin)
        n = len(layers)
        cal = calib["layers"]
        sa = [float(cal[str(L)]["A"]) / QMAX for L in range(n)]
        sw = [float(cal[str(L)]["W"]) / QMAX for L in range(n)]
        qw = [q(m.weight.detach(), sw[L]) for L, (_nm, m) in enumerate(layers)]
        qb = [None if m.bias is None else torch.round(m.bias.detach() / (sa[L] * sw[L]))
              for L, (_nm, m) in enumerate(layers)]
        req = {}
        for L in range(n - 1):
            steps = sorted({sa[c] for c in build_program(twin32, L).consumers})
            if len(steps) != 1:
                raise ValueError(f"layer {L}: consumers carry steps {steps}, not one")
            req[L] = steps[0]
        if avgpool_rail == "input":
            mods = dict(twin.named_modules())
            for L in range(n - 1):
                p = avgpool_on_path(twin, layers[L][0])
                if p is None:
                    continue
                if avgpool_range is not None:
                    req[L] = avgpool_range / QMAX
                else:
                    seen = []
                    h = mods[p].register_forward_pre_hook(lambda _m, inp: seen.append(inp[0].abs().max()))
                    with torch.no_grad():
                        twin(X.double())
                    h.remove()
                    req[L] = float(max(seen)) / QMAX
        # Integer weights and biases: every GEMM sums INT8 codes exactly (integers in float64) and is scaled
        # by sa * sw once, as the array plus post-processing does. A float GEMM of scaled operands would leave
        # last-ulp noise that decides exact logit ties (integer logits tie) by batch layout and CPU.
        chain = copy.deepcopy(twin)
        cl = enumerate_sa_layers_general(chain)
        with torch.no_grad():
            for L, (_nm, m) in enumerate(cl):
                m.weight.copy_(qw[L])
                if m.bias is not None:
                    m.bias.copy_(qb[L])
        from phase2.seuline.graph import gemm_names

        # The same integer network cut after the target, for the suffix of every flip (prefix() / suffix_logits()).
        qmodel = copy.deepcopy(chain)
        self.names = [nm for nm, _m in cl]
        if gemm_names(qmodel) != self.names:
            raise AssertionError("GEMM order of the chain differs from the program's")
        self.prog = build_program(qmodel, target, dtype=torch.float64)
        self.gemm_index = {nm: L for L, nm in enumerate(self.names)}
        self.sa, self.req, self.q = sa, req, q
        self.sw, self.qw, self.qb, self.qmodel = sw, qw, qb, qmodel
        self.torch, self.chain, self.n, self.target = torch, chain, n, target
        self.module = cl[target][1]
        self.is_conv = isinstance(self.module, nn.Conv2d)
        self.wq = qw[target].reshape(qw[target].shape[0], -1).numpy().astype(np.int64)
        # One weight matrix for every image: an FC layer's K x N copy per cached image fills memory.
        self.B = np.ascontiguousarray(self.wq.T)
        self.bias = None if qb[target] is None else qb[target].numpy().astype(np.int64)
        self.scale = sa[target] * sw[target]
        self.delta = None
        self.x_int = None
        self.sum_raw = None

        def pre(_m, inp, L):
            xq = q(inp[0], sa[L])
            if L == target:
                self.x_int = xq.detach()
            return (xq,)

        def post(_m, _i, out, L):
            out = out * (sa[L] * sw[L])
            if L == target:
                self.sum_raw = out.detach()
                if self.delta is not None:
                    out = out + self.delta.view_as(out) * self.scale
            return out if L == n - 1 else q(out, req[L]) * req[L]

        for L, (_nm, m) in enumerate(cl):
            m.register_forward_pre_hook(lambda m_, i_, L=L: pre(m_, i_, L))
            m.register_forward_hook(lambda m_, i_, o_, L=L: post(m_, i_, o_, L))

    def logits(self, X, delta=None):
        torch = self.torch
        self.delta = None if delta is None else torch.as_tensor(delta, dtype=torch.float64)
        with torch.no_grad():
            out = self.chain(X.double())
        self.delta = None
        return out

    def prefix(self, X, chunk: int = 256):
        """One pass of the chain per image up to the end: the target's INT8 input, its sum (before the
        requantizer, in the chain's units), the constants its suffix reads, and the clean logits."""
        import torch.fx as fx

        torch, prog, ch = self.torch, self.prog, self
        keep = set(prog.consts.values())

        class Interp(fx.Interpreter):
            def __init__(s, gm):
                super().__init__(gm)
                s.seen = {}

            def call_module(s, target, args, kwargs):
                m = s.fetch_attr(target)
                k = ch.gemm_index.get(target)
                if k is None:
                    return m(*args, **kwargs)
                xq = ch.q(args[0], ch.sa[k])
                out = m(xq) * (ch.sa[k] * ch.sw[k])
                if k == ch.target:
                    s.xin, s.raw = xq, out
                return out if k == ch.n - 1 else ch.q(out, ch.req[k]) * ch.req[k]

            def run_node(s, node):
                v = super().run_node(node)
                if node.name in keep:
                    s.seen[node.name] = v
                return v

        xs, zs, lg = [], [], []
        cs = {s: [] for s in prog.consts}
        with torch.no_grad():
            for a in range(0, len(X), chunk):
                it = Interp(prog.gm)
                lg.append(it.run(X[a:a + chunk].double()))
                xs.append(it.xin)
                zs.append(it.raw)
                for s, nm in prog.consts.items():
                    cs[s].append(it.seen[nm])
        return torch.cat(xs), torch.cat(zs), {s: torch.cat(v) for s, v in cs.items()}, torch.cat(lg)

    def suffix_logits(self, zsum, consts):
        """The chain after the target, from the target's sum ``zsum`` (batch, *shape, chain units)."""
        from phase2.seuline.graph import apply

        prog, q, sa, req, n, t = self.prog, self.q, self.sa, self.req, self.n, self.target
        v = [None] * prog.n_slots
        v[0] = zsum if t == n - 1 else q(zsum, req[t]) * req[t]
        for s, c in consts.items():
            v[s] = c
        with self.torch.no_grad():
            for op in prog.ops:
                xs = [v[i] for i in op.ins]
                k = op.p.get("gemm")
                if k is not None:
                    xs[0] = q(xs[0], sa[k])
                y = apply(op, *xs)
                if k is not None:
                    y = y * (sa[k] * self.sw[k])
                    if k != n - 1:
                        y = q(y, req[k]) * req[k]
                v[op.out] = y
        return v[prog.out_slot]

    def gemm_operands(self, x_int, sum_raw):
        """The target layer's INT8 GEMM operands of one image from its cached prefix: A (M, K), B (K, N), INT GEMM."""
        from phase1.conv2d import im2col

        x = x_int.numpy().astype(np.int64)
        m = self.module
        if self.is_conv:
            kh, kw = m.kernel_size
            sh, sw = m.stride
            ph, pw = m.padding
            if tuple(m.dilation) != (1, 1) or m.groups != 1:
                raise ValueError("dilated or grouped convolutions are not supported")
            A = np.ascontiguousarray(im2col(x.astype(np.int8), kh, kw, sh, sw, ph, pw).T).astype(np.int64)
        else:
            A = x.reshape(1, -1)
        B = self.B
        G = A @ B
        # The chain's own sum of the layer, in INT units, must be this GEMM plus the bias: it catches an
        # im2col whose K order differs from the weight's, which the RTL-vs-GEMM check cannot see.
        Z = np.rint(sum_raw[0].numpy() / self.scale).astype(np.int64).reshape(G.shape[1], -1).T
        want = G + (0 if self.bias is None else self.bias[None, :])
        if not np.array_equal(Z, want):
            raise AssertionError("the chain's layer sum differs from im2col x weights + bias")
        return A, B, G


def layer_change(S: np.ndarray, dv) -> np.ndarray:
    """The change of the layer's INT32 sums when one pass's output tile changes by ``dv``.

    A cell's partials over its K passes add in INT32 (the drivers' ``C += O_partial`` in int32,
    ``board_chain``), so the faulty sum is wrap32(S + dv): an accumulator bit-31 flip of a pass
    whose partial differs in sign from the cell's whole sum lands on the other rail.
    """
    d = np.rint(np.asarray(dv, np.float64)).astype(np.int64)
    return ((S + d + (1 << 31)) % (1 << 32)) - (1 << 31) - S


class Int8Judge:
    """Verdicts of points ``(key, image, cells, INT change)``: does the chain's class change.

    The fault-free prefix of every image (up to and through the struck layer) runs once;
    each point then runs only the requantizer of ``Z + change`` and the layers after it.
    The first batch is also run through the whole chain and must give the same logits.
    With ``ctx`` the exact engine's F2 margin is judged beside it (``ff``).
    """

    def __init__(self, chain: Chain, X, ctx=None, chunk: int = 512, batch: int = 256):
        self.ch, self.X, self.ctx, self.chunk, self.batch = chain, X, ctx, chunk, batch
        self.xin, self.zraw, self.consts, lg = chain.prefix(X)
        self.clean = lg.argmax(1).numpy()
        z = self.zraw
        M = int(z.shape[2] * z.shape[3]) if z.dim() == 4 else 1
        b = chain.qb[chain.target]
        bias = 0 if b is None else np.repeat(b.numpy().astype(np.int64), M)
        # The clean integer sum of every cell (bias excluded), cell = n * M + m as in the deltas.
        self.S = np.rint(z.reshape(z.shape[0], -1).numpy() / chain.scale).astype(np.int64) - bias
        self.pend, self.out = [], []
        self.checked = False
        self.seconds = 0.0
        self.n_wrapped = 0

    def add(self, key, il: int, cells, dv):
        eff = layer_change(self.S[il, cells], dv)
        self.n_wrapped += int(not np.array_equal(eff, np.rint(np.asarray(dv, np.float64))))
        self.pend.append((key, il, cells, eff.astype(np.float64)))
        if len(self.pend) >= self.batch:
            self.flush()

    def flush(self):
        if not self.pend:
            return
        t0 = time.perf_counter()
        torch, ch = self.ch.torch, self.ch
        im = torch.as_tensor([p[1] for p in self.pend], dtype=torch.long)
        Z = self.zraw[im].clone()
        flat = Z.view(len(self.pend), -1)
        for j, (_k, _il, cells, dv) in enumerate(self.pend):
            flat[j, torch.as_tensor(cells, dtype=torch.long)] += torch.as_tensor(dv, dtype=torch.float64) * ch.scale
        L = ch.suffix_logits(Z, {s: c[im] for s, c in self.consts.items()})
        f8 = L.argmax(1).numpy() != self.clean[im.numpy()]
        if not self.checked:
            D = np.zeros((len(self.pend), flat.shape[1]))
            for j, (_k, _il, cells, dv) in enumerate(self.pend):
                D[j, cells] = dv
            full = ch.logits(self.X[im], D)
            gap = float((full - L).abs().max())
            if not torch.equal(full.argmax(1), L.argmax(1)) or gap > 1e-9 * (1.0 + float(full.abs().max())):
                raise AssertionError(f"cached suffix differs from the whole chain (max |dlogit| {gap})")
            self.checked = True
        ff = None
        if self.ctx is not None:
            from phase2.seuline.events import _margins

            ff = _margins(self.ctx, [(p[1], p[2], p[3]) for p in self.pend], self.chunk) < 0
        for j, p in enumerate(self.pend):
            self.out.append((p[0], bool(f8[j]), None if ff is None else bool(ff[j])))
        self.pend.clear()
        self.seconds += time.perf_counter() - t0


def _flip8(v, bit: int) -> int:
    u = (int(v) & 0xFF) ^ (1 << bit)
    return u - 256 if u & 0x80 else u


def _tval(df: str, a: np.ndarray, b: np.ndarray) -> int:
    return {"WS": a.shape[0], "IS": b.shape[1], "OS": a.shape[1]}[df]


class Rtl:
    """Golden and faulty RTL runs of a pass in one PID-scoped scratch directory."""

    def __init__(self, df: str, R: int, C: int, work: Path):
        from phase1.fault_mapping import TileDims, mfault

        self.mf, self.TileDims, self.df, self.R, self.C = mfault, TileDims, df, R, C
        self.work = work
        self.seconds = 0.0
        self.runs = 0

    def run(self, a, b, event=None) -> np.ndarray:
        T = _tval(self.df, a, b)
        tile = self.TileDims(pe_rows=self.R, pe_cols=self.C, m_tile=T, n_tile=T, k_tile=T)
        t0 = time.perf_counter()
        out = self.mf.run_event(self.df, tile, a.astype(np.int8), b.astype(np.int8), self.work, event)
        self.seconds += time.perf_counter() - t0
        self.runs += 1
        return np.asarray(out, np.int64)

    def flip(self, a, b, g, t: int, reg: int, r: int, c: int, bit: int):
        """Faulty tile of one single-bit upset at cycle ``t`` and how it was produced (method 0..3)."""
        mf = self.mf
        held = HELD[self.df]
        if t == 1 and reg == held:
            if self.df == "WS":
                b2 = b.copy()
                b2[r, c] = _flip8(b[r, c], bit)
                return self.run(a, b2), 1
            if self.df == "IS":
                a2 = a.copy()
                a2[r, c] = _flip8(a[r, c], bit)
                return self.run(a2, b), 1
            if r + c >= 1:
                return self.run(a, b, mf.Event(2, (mf.Strike(r, c, m2=1 << bit),))), 2
            f = g.copy()
            u = (int(g[0, 0]) + (1 << bit)) & 0xFFFFFFFF
            f[0, 0] = u - (1 << 32) if u & 0x80000000 else u
            return f, 3
        m = [0, 0, 0]
        m[reg] = 1 << bit
        return self.run(a, b, mf.Event(int(t), (mf.Strike(r, c, m0=m[0], m1=m[1], m2=m[2]),))), 0


def _setup_images(args, u):
    """The exact engine's context (images, F2, rails) for the draws ``u``, and the same images as tensors."""
    import torch

    from phase2.dataset import image_index, make_image_dataset
    from phase2.seuline.events import _setup

    ctx = _setup(types.SimpleNamespace(**{**vars(args), "kind": "rtlsfi"}), u)
    ds = make_image_dataset(args.dataset_name, args.dataset, split="test", device="cpu")
    from phase2.float_twin import to_float_twin
    from phase2.model_io import load_model

    twin, _ = to_float_twin(load_model(args.model_module, args.checkpoint))
    twin.eval()
    ds.restrict_to_clean_correct(twin)
    idx = ds._indices
    img = image_index(np.asarray(u), len(idx))
    if not np.array_equal(img, ctx["img"]):
        raise AssertionError("image draw differs from the exact engine's")
    uimg = np.unique(img)
    X = torch.stack([ds._ds[int(idx[i])][0] for i in uimg]).float()
    y = np.array([int(ds._ds[int(idx[i])][1]) for i in uimg])
    return ctx, twin, X, y
