"""Monte Carlo fault injection on the RTL of the board design, in simulation.

The campaign of fv_sfi.py, the PYNQ-Z2 campaign, run on fv_core in Icarus Verilog
(tb_fv_mc.v) instead of the programmable logic. A sample is one single-bit upset
drawn uniformly over the injector's fault space of one inference, i.e. every
flip-flop bit of the array (input 8, weight 8, accumulator --acc-bits per PE) at
every injectable clock edge of every pass of every layer (fv_sfi.fault_space),
with an image drawn uniformly from the package pool, and no use of the library,
the population or any verdict of the framework. The struck pass runs on the RTL;
the other passes of the struck layer and the other layers are exact in numpy, as
in the board's pass mode. The sample fails when the class of the INT8 chain
(board_chain.py) differs from the clean class of the same image.

Modes
  uniform  --n samples of the whole fault space; an array task draws from its own
           seed stream and its own slice of the image pool (images i with
           i % ntasks == task), with n in proportion to the slice, so that the
           tasks together are one uniform sample.
  replay   the rows of a board campaign (fv_sfi.py output): the same upsets on the
           same images, the verdicts compared row by row with the board's.
  tmr      --hset: the hardened PEs are register-TMR (fv_core_tmr); samples only
           in the flip-flops of the hardened PEs, the copy drawn uniformly.
  sched    --schedule l:level,...: samples only in the protected layers, executed
           with redundancy. Level 1 runs every pass twice on the array (the upset
           in either run) and a third time on a mismatch; level 2 copies row 0 of
           the stationary tile into row 1 and runs again on a mismatch of the two
           rows (IS and OS, a layer whose output positions fit in row 0).

python fv_mc.py --pkg board_lenet5.npz --df WS --acc-bits 19 --mode uniform --n 20000 \
       --task 0 --ntasks 256 --out mc_lenet5_WS_t000.npz
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FV_ROOT = HERE.parent
sys.path.insert(0, str(FV_ROOT / "host"))

import fv_gemm as fg  # noqa: E402
import fv_pack as fp  # noqa: E402
from fv_replay import df_meta  # noqa: E402
from fv_sfi import fault_space  # noqa: E402

DF_CODE = {"WS": 0, "IS": 1, "OS": 2}


def load_chain_module(path: Path):
    spec = importlib.util.spec_from_file_location("board_chain", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Chain:
    """board_chain.chain_numpy for one image, with every GEMM in float64 (exact: a sum of
    INT8 products stays far below 2^53), keeping what a re-run from one GEMM needs."""

    def __init__(self, bc, pkg):
        self.bc, self.pkg = bc, pkg
        m = pkg["meta"]
        self.n, self.sa, self.sw, self.req = m["n_gemm"], m["sa"], m["sw"], m["req"]
        self.ops, self.n_slots, self.out_slot = m["ops"], m["n_slots"], m["out_slot"]
        self.Bi, self.Bf, self.op_of = {}, {}, {}
        for i, op in enumerate(self.ops):
            if op["kind"] in ("conv2d", "linear"):
                k = op["gemm"]
                w = pkg[f"w{k}"].astype(np.int64)
                Bm = w.reshape(w.shape[0], -1).T
                self.Bi[k] = np.ascontiguousarray(Bm.astype(np.int8))
                self.Bf[k] = np.ascontiguousarray(Bm.astype(np.float64))
                self.op_of[k] = i

    def _gemm_in(self, op, xs, x_int8):
        k, p = op["gemm"], op["p"]
        c = x_int8.astype(np.int64) if k == 0 and op["ins"][0] == 0 else self.bc._codes(xs[0], self.sa[k])
        if op["kind"] == "conv2d":
            if tuple(p["dilation"]) != (1, 1):
                raise NotImplementedError("dilated convolution")
            w = self.pkg[f"w{k}"]
            A, hw = self.bc.im2col(c, w.shape[2], w.shape[3], p["stride"], p["padding"])
        else:
            A, hw = c.reshape(c.shape[0], 1, -1), None
        return k, A, hw

    def _post(self, op, k, S, hw):
        S = ((S + (1 << 31)) % (1 << 32)) - (1 << 31)
        b = self.pkg.get(f"b{k}")
        tot = S + (0 if b is None else b.astype(np.int64)[None, None, :])
        y = tot.astype(np.float64) * (self.sa[k] * self.sw[k])
        y = y.transpose(0, 2, 1).reshape(y.shape[0], -1, hw[0], hw[1]) if op["kind"] == "conv2d" else y[:, 0, :]
        if k != self.n - 1:
            y = self.bc._codes(y, self.req[k]).astype(np.float64) * self.req[k]
        return y

    def _other(self, op, xs):
        p, kind = op["p"], op["kind"]
        if kind == "relu":
            return np.maximum(xs[0], 0.0)
        if kind in ("maxpool", "avgpool"):
            return self.bc._pool(xs[0], p, kind)
        if kind == "flatten":
            if (p["start_dim"], p["end_dim"]) != (1, -1):
                raise NotImplementedError("flatten other than (1, -1)")
            return xs[0].reshape(xs[0].shape[0], -1)
        if kind == "add":
            return xs[0] + xs[1]
        if kind == "identity":
            return xs[0]
        raise ValueError(f"unknown operation {kind!r}")

    def _run(self, x_int8, start, v, outs, k_new=None, S_new=None, state=None):
        for i in range(start, len(self.ops)):
            op = self.ops[i]
            xs = [v[j] for j in op["ins"]]
            if op["kind"] in ("conv2d", "linear"):
                if op["gemm"] == k_new:
                    k, hw = k_new, state["hw"][k_new]
                    S = S_new[None]
                else:
                    k, A, hw = self._gemm_in(op, xs, x_int8)
                    S = (A[0].astype(np.float64) @ self.Bf[k]).astype(np.int64)[None]
                    if state is not None and k_new is None:
                        state["A"][k] = A[0].astype(np.int8)
                        state["S"][k] = S[0]
                        state["hw"][k] = hw
                y = self._post(op, k, S, hw)
            else:
                y = self._other(op, xs)
            v[op["out"]] = y
            outs[i] = y
        return v[self.out_slot]

    def forward(self, x_int8) -> dict:
        """x_int8: one image, (1, *input_shape). The state of its clean run."""
        x_int8 = np.asarray(x_int8)
        v = [None] * self.n_slots
        v[0] = x_int8.astype(np.float64) * self.sa[0]
        state = {"x": x_int8, "A": {}, "S": {}, "hw": {}, "outs": [None] * len(self.ops)}
        logits = self._run(x_int8, 0, v, state["outs"], state=state)
        state["logits"] = logits
        state["cls"] = int(np.argmax(logits[0]))
        return state

    def resume(self, state, k: int, S_new: np.ndarray) -> np.ndarray:
        """Logits when GEMM k's sum (M x N, before the wrap to INT32) is S_new."""
        x_int8 = state["x"]
        v = [None] * self.n_slots
        v[0] = x_int8.astype(np.float64) * self.sa[0]
        i0 = self.op_of[k]
        outs = list(state["outs"])
        for i in range(i0):
            v[self.ops[i]["out"]] = outs[i]
        return self._run(x_int8, i0, v, outs, k_new=k, S_new=S_new, state=state)


def _pad(x: np.ndarray, shape) -> np.ndarray:
    out = np.zeros(shape, np.int8)
    out[: x.shape[0], : x.shape[1]] = x
    return out


class LayerPasses:
    """The passes of one layer in fv_gemm.passes order, cut straight from the padded
    matrices of an image (fv_gemm.passes rebuilds them for every pass)."""

    def __init__(self, df: str, A_shape, B_int8: np.ndarray, rows: int, cols: int, chunk: int):
        self.df, self.rows, self.cols, self.chunk = df, rows, cols, int(chunk)
        M, K = A_shape
        N = B_int8.shape[1]
        self.M, self.K, self.N = M, K, N
        self.keys, self.place = [], []
        A0 = np.zeros((M, K), np.int8)
        for key, _, _, pl in fg.passes(df, A0, B_int8, rows, cols, self.chunk):
            self.keys.append(key)
            self.place.append(pl)
        R, C = rows, cols
        if df == "WS":
            self.K_pad, self.N_pad = -(-K // R) * R, -(-N // C) * C
            self.Bp = _pad(B_int8, (self.K_pad, self.N_pad))
        elif df == "IS":
            self.M_pad, self.K_pad = -(-M // R) * R, -(-K // C) * C
            self.Bp = _pad(B_int8, (self.K_pad, N))
        else:
            self.M_pad, self.N_pad = -(-M // R) * R, -(-N // C) * C
            self.Bp = _pad(B_int8, (K, self.N_pad))

    def pad_a(self, A: np.ndarray) -> np.ndarray:
        if self.df == "WS":
            return _pad(A, (self.M, self.K_pad))
        if self.df == "IS":
            return _pad(A, (self.M_pad, self.K_pad))
        return _pad(A, (self.M_pad, self.K))

    def operands(self, Ap: np.ndarray, p: int):
        key = self.keys[p]
        R, C, ch = self.rows, self.cols, self.chunk
        if self.df == "WS":
            mc = min(self.M, ch)
            m0 = key.m * mc
            m1 = min(m0 + mc, self.M)
            A_sub = np.zeros((mc, R), np.int8)
            A_sub[: m1 - m0] = Ap[m0:m1, key.k * R:(key.k + 1) * R]
            B_sub = self.Bp[key.k * R:(key.k + 1) * R, key.n * C:(key.n + 1) * C]
        elif self.df == "IS":
            nc = min(self.N, ch)
            n0 = key.n * nc
            n1 = min(n0 + nc, self.N)
            A_sub = Ap[key.m * R:(key.m + 1) * R, key.k * C:(key.k + 1) * C]
            B_sub = np.zeros((C, nc), np.int8)
            B_sub[:, : n1 - n0] = self.Bp[key.k * C:(key.k + 1) * C, n0:n1]
        else:
            kc = min(self.K, ch)
            k0 = key.k * kc
            k1 = min(k0 + kc, self.K)
            A_sub = np.zeros((R, kc), np.int8)
            A_sub[:, : k1 - k0] = Ap[key.m * R:(key.m + 1) * R, k0:k1]
            B_sub = np.zeros((kc, C), np.int8)
            B_sub[: k1 - k0, :] = self.Bp[k0:k1, key.n * C:(key.n + 1) * C]
        return np.ascontiguousarray(A_sub), np.ascontiguousarray(B_sub)

    def add_delta(self, S: np.ndarray, p: int, D: np.ndarray) -> np.ndarray:
        """S (M x N, int64) plus the change D of pass p's output tile, placed as fv_gemm.gemm
        accumulates the tile and cut to the layer's M x N."""
        kind, r0, r1, c0, c1 = self.place[p]
        if kind == "rows":
            blk = D[: r1 - r0]
        elif kind == "cols":
            blk = D[:, : c1 - c0]
        else:
            blk = D
        rr1, cc1 = min(r1, self.M), min(c1, self.N)
        out = S.copy()
        if rr1 > r0 and cc1 > c0:
            out[r0:rr1, c0:cc1] += blk[: rr1 - r0, : cc1 - c0].astype(np.int64)
        return out


class Rtl:
    """fv_core in Icarus Verilog through tb_fv_mc.v, many passes per simulator run."""

    def __init__(self, work: Path, df: str, pe: int, acc_bits: int, hset: int = 0, tmr: bool = False,
                 depth: int = 512, phase1_root: Path | None = None):
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.df, self.pe, self.acc_bits, self.tmr = df, pe, acc_bits, tmr
        p1 = Path(phase1_root or os.environ.get("PHASE1_ROOT", FV_ROOT.parent / "phase1_fault_library"))
        pe_dir = p1 / "rtl" / "pe"
        src = [pe_dir / "pe_mul_exact.v", pe_dir / "pe_ws_mfault.v", pe_dir / "pe_is_mfault.v",
               pe_dir / "pe_os_mfault.v", FV_ROOT / "rtl" / "fv_array.v", FV_ROOT / "rtl" / "fv_core.v"]
        defs = []
        if tmr:
            r = HERE / "rtl"
            src += [r / "pe_ws_mfault_tmr.v", r / "pe_is_mfault_tmr.v", r / "pe_os_mfault_tmr.v",
                    r / "fv_array_tmr.v", r / "fv_core_tmr.v"]
            defs = ["-DTMR", "-P", f"tb_fv_mc.HSET={pe * pe}'d{hset}"]
        src.append(HERE / "tb_fv_mc.v")
        self.sim = self.work / "sim"
        cmd = ["iverilog", "-g2012", "-o", str(self.sim), "-s", "tb_fv_mc",
               "-P", f"tb_fv_mc.DF={DF_CODE[df]}", "-P", f"tb_fv_mc.PE_ROWS={pe}",
               "-P", f"tb_fv_mc.PE_COLS={pe}", "-P", f"tb_fv_mc.DEPTH={depth}",
               "-P", f"tb_fv_mc.ACC_BITS={acc_bits}", *defs, *map(str, src)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError("iverilog failed:\n" + r.stdout + r.stderr)
        self.passes = 0
        self.seconds = 0.0

    def run(self, blocks):
        """blocks: (A_sub, B_sub, Upset or None, copy). Output tiles (int32), one per block."""
        rows = cols = self.pe
        parts, meta = [], []
        for A_sub, B_sub, up, copy in blocks:
            length = fp.tile_length(self.df, A_sub, B_sub)
            L = fp.n_compute(rows, cols, length)
            if up is None:
                en, cyc, pe_rc, reg, bit = 0, 0, 0, 0, 0
            else:
                up.check(rows, cols)
                en, cyc, pe_rc, reg, bit = 1, up.cycle, up.pe_r | (up.pe_c << 8), up.reg, up.bit
            st = fp.stationary_words(self.df, A_sub, B_sub)
            sw = fp.stream_words(self.df, A_sub, B_sub, rows, cols)
            parts.append(f"{length:x} {en:x} {cyc:x} {pe_rc:x} {reg:x} {bit:x} {int(copy):x} "
                         f"{len(st):x} {sw.shape[0]:x} {L:x}\n")
            if len(st):
                parts.append("\n".join(f"{int(x):x}" for x in st) + "\n")
            parts.append("\n".join(f"{int(x):x}" for x in sw.ravel()) + "\n")
            meta.append((length, L))
        prog = self.work / "prog.txt"
        prog.write_text("".join(parts))
        t0 = time.time()
        r = subprocess.run(["vvp", "-n", str(self.sim), "+PROG=prog.txt"], cwd=self.work, capture_output=True,
                           text=True, timeout=3600)
        self.seconds += time.time() - t0
        if r.returncode != 0 or f"FV_DONE runs={len(blocks)}" not in r.stdout or "ERROR" in r.stdout:
            raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
        words = np.array([int(x, 16) for x in (self.work / "fv_out.txt").read_text().split()], np.uint32)
        outs, at = [], 0
        for length, L in meta:
            n = rows * cols if self.df == "OS" else rows * L if self.df == "IS" else cols * L
            outs.append(fp.unpack_output(self.df, words[at:at + n], rows, cols, length))
            at += n
        if at != len(words):
            raise RuntimeError(f"{len(words)} output words for {at} expected")
        self.passes += len(blocks)
        return outs


def widths():
    return (fp.REG_BITS[fp.REG_INPUT], fp.REG_BITS[fp.REG_WEIGHT], fp.REG_BITS[fp.REG_PSUM])


def draw(space, pe: int, n: int, rng, images: np.ndarray, slots=None, pes=None) -> dict:
    """fv_sfi.draw restricted, if given, to the passes in ``slots`` and the PEs in ``pes``."""
    edges = np.array([s[3] for s in space], np.int64)
    if slots is not None:
        keep = np.zeros(len(space), bool)
        keep[np.asarray(slots, np.int64)] = True
        edges = np.where(keep, edges, 0)
    cum = np.cumsum(edges)
    W = widths()
    bits = sum(W)
    u = rng.integers(0, int(cum[-1]), size=n)
    j = np.searchsorted(cum, u, side="right")
    off = u - np.concatenate([[0], cum[:-1]])[j]
    if pes is None:
        pe_idx = rng.integers(0, pe * pe, size=n)
        n_pe = pe * pe
    else:
        pes = np.asarray(pes, np.int64)
        pe_idx = pes[rng.integers(0, len(pes), size=n)]
        n_pe = len(pes)
    bit = rng.integers(0, bits, size=n)
    img = images[rng.integers(0, len(images), size=n)]
    reg = np.where(bit < W[0], 0, np.where(bit < W[0] + W[1], 1, 2))
    rbit = bit - np.where(reg == 0, 0, np.where(reg == 1, W[0], W[0] + W[1]))
    d = {"slot": j, "cycle": off + 1, "r": pe_idx // pe, "c": pe_idx % pe, "reg": reg, "bit": rbit, "image": img}
    return d, int(cum[-1]) * n_pe * bits


def parse_pes(s: str) -> list[tuple[int, int]]:
    return [tuple(int(v) for v in t.split(",")) for t in s.split(";") if t.strip()]


def parse_schedule(s: str) -> dict[int, int]:
    return {int(a): int(b) for a, b in (t.split(":") for t in s.split(",") if t.strip())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True, type=Path)
    ap.add_argument("--chain", default=str(FV_ROOT / "host" / "board_chain.py"))
    ap.add_argument("--df", required=True, choices=list(DF_CODE))
    ap.add_argument("--pe", type=int, default=8)
    ap.add_argument("--acc-bits", type=int, default=32)
    ap.add_argument("--mode", required=True, choices=["uniform", "replay", "tmr", "sched"])
    ap.add_argument("--n", type=int, default=0, help="samples of the whole campaign (split over the tasks)")
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--replay", type=Path, help="replay: board campaign json (fv_sfi.py)")
    ap.add_argument("--hset", default="", help="tmr: hardened PEs 'r,c;r,c;...'")
    ap.add_argument("--schedule", default="", help="sched: protected layers 'layer:level,...'")
    ap.add_argument("--batch", type=int, default=400, help="passes per simulator run")
    ap.add_argument("--work", type=Path, default=Path("mc_work"))
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    fp.set_acc_bits(a.acc_bits)
    t_start = time.time()

    bc = load_chain_module(Path(a.chain))
    pkg = bc.load_package(a.pkg)
    chain = Chain(bc, pkg)
    chunks = df_meta(pkg, a.pe, a.df)["chunk"]
    space = fault_space(pkg, bc, a.df, a.pe, chunks)
    n_img = len(pkg["images"])
    rng = np.random.default_rng([a.seed, a.task, DF_CODE[a.df]])

    # The pass slots of each layer, in fv_sfi.fault_space order.
    layer_of_slot = np.array([s[0] for s in space], np.int64)
    p_of_slot = np.array([s[1] for s in space], np.int64)
    first_slot = {}
    for j, (layer, p, _, _) in enumerate(space):
        first_slot.setdefault(layer, j)

    hset_mask, hset_pes, sched = 0, None, {}
    if a.mode == "tmr":
        pes_rc = parse_pes(a.hset)
        hset_pes = [r * a.pe + c for r, c in pes_rc]
        for q in hset_pes:
            hset_mask |= 1 << q
    if a.mode == "sched":
        sched = parse_schedule(a.schedule)

    if a.mode == "replay":
        rep = json.loads(Path(a.replay).read_text())
        rows = rep["rows"][a.task::a.ntasks]
        slot = np.array([first_slot[r["layer"]] + r["p"] for r in rows], np.int64)
        d = {"slot": slot, "cycle": np.array([r["cycle"] for r in rows]), "r": np.array([r["r"] for r in rows]),
             "c": np.array([r["c"] for r in rows]), "reg": np.array([r["reg"] for r in rows]),
             "bit": np.array([r["bit"] for r in rows]), "image": np.array([r["image"] for r in rows])}
        board_fail = np.array([r["fail"] for r in rows], np.int8)
        board_i = np.array([r["i"] for r in rows], np.int64)
        space_size = int(rep["summary"]["space_bitcycles"])
        n = len(rows)
    else:
        images = np.arange(a.task, n_img, a.ntasks, dtype=np.int64)
        n = int(round(a.n * len(images) / n_img))
        slots = pes = None
        if a.mode == "tmr":
            pes = hset_pes
        if a.mode == "sched":
            slots = [j for j in range(len(space)) if int(layer_of_slot[j]) in sched]
        d, space_size = draw(space, a.pe, n, rng, images, slots=slots, pes=pes)
        if a.mode == "tmr":
            space_size *= 3    # three copies of every flip-flop of a hardened PE
    copy = rng.integers(0, 3, size=n) if a.mode == "tmr" else np.zeros(n, np.int64)
    run = np.zeros(n, np.int64)
    if a.mode == "sched":
        lv = np.array([sched[int(layer_of_slot[j])] for j in d["slot"]], np.int64)
        run = np.where(lv == 1, rng.integers(0, 2, size=n), 0)
        # Level 1 runs every pass of the layer twice: the protected space counts both runs.
        space_size = int(sum((2 if sched[int(layer_of_slot[j])] == 1 else 1) * space[j][3]
                             for j in range(len(space)) if int(layer_of_slot[j]) in sched)) \
            * a.pe * a.pe * sum(widths())

    rtl = Rtl(a.work, a.df, a.pe, a.acc_bits, hset=hset_mask, tmr=(a.mode == "tmr"))
    passes_of = {}

    def layer_passes(layer, state):
        if layer not in passes_of:
            passes_of[layer] = LayerPasses(a.df, state["A"][layer].shape, chain.Bi[layer], a.pe, a.pe,
                                           int(chunks[layer]))
        return passes_of[layer]

    order = np.argsort(d["image"], kind="stable")
    changed = np.zeros(n, np.int8)
    fail = np.zeros(n, np.int8)
    clean_cls = np.full(n, -1, np.int64)
    states, apad = {}, {}
    pending = []          # (sample index, blocks, how)
    t_chain = 0.0

    def finish(batch):
        nonlocal t_chain
        blocks, owners = [], []
        for idx, blks, how in batch:
            for b in blks:
                blocks.append(b)
                owners.append(idx)
        outs = rtl.run(blocks)
        at = 0
        for idx, blks, how in batch:
            got = outs[at:at + len(blks)]
            at += len(blks)
            layer, p = int(layer_of_slot[d["slot"][idx]]), int(p_of_slot[d["slot"][idx]])
            st = states[int(d["image"][idx])]
            lp = passes_of[layer]
            A_sub, B_sub = blks[0][0], blks[0][1]
            ref = A_sub.astype(np.int32) @ B_sub.astype(np.int32)
            if how == "plain":
                O = got[0]
                D = O.astype(np.int64) - ref
            elif how == "l1":
                O = got[0] if np.array_equal(got[0], got[1]) else got[2]
                D = O.astype(np.int64) - ref
            elif how[0] == "l2":
                u = how[1]
                O = got[0] if np.array_equal(got[0][:u], got[0][u:2 * u]) else got[1]
                # rows u.. are copies, not output positions of the layer
                D = np.zeros(ref.shape, np.int64)
                D[:u] = O[:u].astype(np.int64) - ref[:u]
            else:
                raise ValueError(how)
            if not D.any():
                continue
            changed[idx] = 1
            t0 = time.time()
            S_new = lp.add_delta(st["S"][layer], p, D)
            logits = chain.resume(st, layer, S_new)
            t_chain += time.time() - t0
            fail[idx] = int(np.argmax(logits[0]) != st["cls"])

    for idx in order:
        idx = int(idx)
        img = int(d["image"][idx])
        if img not in states:
            if not pending:
                # the samples are sorted by image: after a flush no earlier image is needed
                states.clear()
                apad.clear()
            t0 = time.time()
            states[img] = chain.forward(pkg["images"][img:img + 1])
            t_chain += time.time() - t0
        st = states[img]
        clean_cls[idx] = st["cls"]
        slot = int(d["slot"][idx])
        layer, p = int(layer_of_slot[slot]), int(p_of_slot[slot])
        lp = layer_passes(layer, st)
        key = (img, layer)
        if key not in apad:
            apad[key] = lp.pad_a(st["A"][layer])
        A_sub, B_sub = lp.operands(apad[key], p)
        up = fp.Upset(pe_r=int(d["r"][idx]), pe_c=int(d["c"][idx]), reg=int(d["reg"][idx]),
                      bit=int(d["bit"][idx]), cycle=int(d["cycle"][idx]))
        if a.mode == "sched" and sched[layer] == 1:
            # the struck run (first or second execution, run[idx]), the other run, and the
            # fault-free third run that a mismatch of the first two triggers
            blks = [(A_sub, B_sub, up, 0), (A_sub, B_sub, None, 0), (A_sub, B_sub, None, 0)]
            how = "l1"
        elif a.mode == "sched" and sched[layer] == 2:
            # the u rows of output positions are copied into the next u idle rows
            u = lp.M
            if a.df == "WS" or 2 * u > a.pe:
                raise SystemExit(f"level 2 on layer {layer}: needs IS or OS and at most {a.pe // 2} output positions")
            A2 = A_sub.copy()
            A2[u:2 * u] = A2[:u]
            blks = [(A2, B_sub, up, 0), (A2, B_sub, None, 0)]
            how = ("l2", u)
        else:
            blks = [(A_sub, B_sub, up, int(copy[idx]))]
            how = "plain"
        pending.append((idx, blks, how))
        if sum(len(b) for _, b, _ in pending) >= a.batch:
            finish(pending)
            pending = []
    if pending:
        finish(pending)

    seconds = time.time() - t_start
    layer = layer_of_slot[d["slot"]]
    out = {"slot": d["slot"], "layer": layer, "p": p_of_slot[d["slot"]], "cycle": d["cycle"], "r": d["r"],
           "c": d["c"], "reg": d["reg"], "bit": d["bit"], "image": d["image"], "copy": copy, "run": run,
           "changed": changed, "fail": fail, "clean_cls": clean_cls}
    head = {"pkg": str(a.pkg), "df": a.df, "pe": a.pe, "acc_bits": a.acc_bits, "mode": a.mode, "seed": a.seed,
            "task": a.task, "ntasks": a.ntasks, "n": int(n), "failures": int(fail.sum()),
            "changed": int(changed.sum()), "space_bitcycles": int(space_size), "hset": a.hset,
            "schedule": a.schedule, "passes": len(space), "image_pool": int(n_img),
            "seconds": seconds, "rtl_seconds": rtl.seconds, "chain_seconds": t_chain, "rtl_passes": rtl.passes}
    if a.mode == "replay":
        out["board_fail"] = board_fail
        out["board_i"] = board_i
        head["board_failures"] = int(board_fail.sum())
        head["disagree"] = int((board_fail != fail).sum())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **{k: np.asarray(v) for k, v in out.items()}, head=json.dumps(head))
    print(json.dumps(head))


if __name__ == "__main__":
    main()
