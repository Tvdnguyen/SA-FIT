"""Statistical fault injection on the PYNQ-Z2, uniform over the whole fault space of one inference.

The fault space is every flip-flop bit of the array (input 8, weight 8 and
accumulator --acc-bits bits per PE, 32 or the bound of the pass) at every injectable clock edge of every pass of
every layer (edge 1 = load or clear, k + 2 = compute edge k). Each sample draws
a point of this space uniformly, and an image uniformly from the package pool,
with no use of the library, the ACE population or any verdict of the exact
evaluation. The bit is flipped on the array by the injector, the struck layer
runs on the array, and the sample fails when the class differs from the clean
class of the same image.

The failure fraction p estimates the failing bit-cycles of one inference,
E = p * |space|, the quantity that the exact evaluation reports as
fail_bitcycles_per_inference (without its load / clear stratum, which the
injector cannot reach). The interval of p is Clopper-Pearson at 95 %.

The sample is fixed by --seed and drawn up front, so an interrupted run resumes
from its checkpoint with --resume.

python fv_sfi.py --bit fv_ws.bit --pkg board_lenet5.npz --df WS --n 16519 --out sfi_lenet5_WS.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

import fv_gemm as fg
import fv_pack as fp
from fv_replay import df_meta, make_hook, open_board


def widths():
    return (fp.REG_BITS[fp.REG_INPUT], fp.REG_BITS[fp.REG_WEIGHT], fp.REG_BITS[fp.REG_PSUM])


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact binomial interval by bisection on the binomial tails (numpy only)."""
    lf = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])

    def cdf(kk: int, p: float) -> float:
        if kk < 0:
            return 0.0
        if kk >= n:
            return 1.0
        j = np.arange(kk + 1)
        lp = lf[n] - lf[j] - lf[n - j] + j * np.log(p) + (n - j) * np.log1p(-p)
        m = lp.max()
        return float(min(1.0, np.exp(m) * np.exp(lp - m).sum()))

    def solve(f, increasing: bool) -> float:
        a, b = 0.0, 1.0
        for _ in range(100):
            c = 0.5 * (a + b)
            if (f(c) < alpha / 2) == increasing:
                a = c
            else:
                b = c
        return 0.5 * (a + b)

    lo = 0.0 if k == 0 else solve(lambda p: 1.0 - cdf(k - 1, p), True)
    hi = 1.0 if k == n else solve(lambda p: cdf(k, p), False)
    return lo, hi


def fault_space(pkg, chain, df: str, pe: int, chunks):
    """(layer, pass index, PassKey, injectable edges) of every pass, from the GEMM shapes of one image."""
    ref = chain.chain_numpy(pkg, pkg["images"][0:1])
    out = []
    for layer, (A, B) in enumerate(ref["gemm_inputs"]):
        for p, (key, A_sub, B_sub, _) in enumerate(fg.passes(df, A[0], B, pe, pe, int(chunks[layer]))):
            length = fp.tile_length(df, A_sub, B_sub)
            # cycle_idx 0 is the reset edge, which clears every register; edges 1 .. L+R+C-1 are injectable
            out.append((layer, p, key, length + 2 * pe - 1))
    return out


def draw(space, n_images: int, pe: int, n: int, seed: int):
    rng = np.random.default_rng(seed)
    edges = np.array([s[3] for s in space], np.int64)
    cum = np.cumsum(edges)
    W = widths()
    bits = sum(W)
    u = rng.integers(0, int(cum[-1]), size=n)
    j = np.searchsorted(cum, u, side="right")
    off = u - np.concatenate([[0], cum[:-1]])[j]
    pe_idx = rng.integers(0, pe * pe, size=n)
    bit = rng.integers(0, bits, size=n)
    img = rng.integers(0, n_images, size=n)
    reg = np.where(bit < W[0], 0, np.where(bit < W[0] + W[1], 1, 2))
    rbit = bit - np.where(reg == 0, 0, np.where(reg == 1, W[0], W[0] + W[1]))
    return [{"pass_slot": int(j[i]), "cycle": int(off[i]) + 1, "r": int(pe_idx[i] // pe), "c": int(pe_idx[i] % pe),
             "reg": int(reg[i]), "bit": int(rbit[i]), "image": int(img[i])} for i in range(n)], int(cum[-1]) * pe * pe * bits


def clean_classes(pkg, chain, pkg_path: Path, kind: str, cache_dir: Path, batch: int = 64):
    """Fault-free class of every image of the pool.

    The package images are the test images that the network classifies correctly, i.e. the
    images the exact evaluation draws from; a test set stored by class (Speech Commands) makes
    any prefix of it a biased pool, so the draw covers all of them. Images without golden logits
    get their class from the fault-free INT8 chain, which the fault-free step checks bit for bit
    against the array on the images that have them.
    """
    g = np.argmax(np.asarray(pkg["golden_logits"]), axis=1)
    if kind == "golden":
        return g[:min(len(pkg["images"]), len(g))]
    cache = cache_dir / f"clean_{Path(pkg_path).stem}.npy"
    if cache.exists():
        cls = np.load(cache)
    else:
        imgs = pkg["images"]
        cls = np.concatenate([np.argmax(chain.chain_numpy(pkg, imgs[i:i + batch])["logits"], axis=1)
                              for i in range(0, len(imgs), batch)])
        np.save(cache, cls)
    if not np.array_equal(cls[:len(g)], g[:len(cls)]):
        raise SystemExit("fault-free chain disagrees with the golden logits")
    return cls


def summary(rows, space_size: int, seconds: float) -> dict:
    n = len(rows)
    k = sum(r["fail"] for r in rows)
    lo, hi = clopper_pearson(k, n) if n else (0.0, 1.0)
    p = k / n if n else 0.0
    return {"samples": n, "failures": k, "p": p, "p_cp95": [lo, hi], "space_bitcycles": space_size,
            "fail_bitcycles_per_inference": p * space_size,
            "fail_bitcycles_per_inference_cp95": [lo * space_size, hi * space_size],
            "per_register": {name: {"samples": sum(r["reg"] == g for r in rows),
                                    "failures": sum(r["fail"] for r in rows if r["reg"] == g)}
                             for g, name in enumerate(("input", "weight", "partial_sum"))},
            "seconds": seconds, "seconds_per_sample": seconds / n if n else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", default="")
    ap.add_argument("--pkg", required=True, type=Path)
    ap.add_argument("--chain", default="board_chain.py")
    ap.add_argument("--df", required=True, choices=["WS", "IS", "OS"])
    ap.add_argument("--pe", type=int, default=8)
    ap.add_argument("--n", type=int, default=16519)
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--acc-bits", type=int, default=32, help="accumulator width of the bitstream")
    ap.add_argument("--pl-layers", default="pass", choices=["struck", "pass"],
                    help="struck: every pass of the struck layer on the array; pass: the struck pass only, "
                         "the fault-free passes in numpy, which the fault-free step checks bit for bit")
    ap.add_argument("--image-pool", default="all", choices=["all", "golden"],
                    help="all: every image of the package, the images the exact evaluation judges; "
                         "golden: the images that carry golden logits")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--checkpoint", type=int, default=250)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--backend", default="board", choices=["board", "tb"])
    ap.add_argument("--work", type=Path, default=Path("fv_tb_work"))
    a = ap.parse_args()
    fp.set_acc_bits(a.acc_bits)

    spec = importlib.util.spec_from_file_location("board_chain", Path(__file__).with_name(a.chain))
    chain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chain)
    pkg = chain.load_package(a.pkg)
    chunks = df_meta(pkg, a.pe, a.df)["chunk"]

    space = fault_space(pkg, chain, a.df, a.pe, chunks)
    golden_cls = clean_classes(pkg, chain, a.pkg, a.image_pool, a.out.parent)
    n_img = len(golden_cls)
    samples, space_size = draw(space, n_img, a.pe, a.n, a.seed)
    head = {"df": a.df, "pe": a.pe, "pkg": str(a.pkg), "bit": a.bit, "seed": a.seed, "n_target": a.n,
            "backend": a.backend, "pl_layers": a.pl_layers, "acc_bits": a.acc_bits, "passes": len(space),
            "edges_per_inference": int(sum(s[3] for s in space)), "image_pool": int(n_img),
            "image_pool_kind": a.image_pool}

    rows, spent = [], 0.0
    if a.resume and a.out.exists():
        old = json.loads(a.out.read_text())
        if {k: old.get(k) for k in head} != head:
            raise SystemExit("checkpoint was written for another campaign")
        rows, spent = old["rows"], float(old["summary"]["seconds"])

    if a.backend == "board":
        board = open_board(a.bit, a.df, a.pe, a.pe, a.acc_bits)
    else:
        from fv_tb import TbBackend
        board = TbBackend(a.work)

    t0 = time.time()

    def save():
        rep = dict(head, summary=summary(rows, space_size, spent + time.time() - t0), rows=rows)
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rep))
        tmp.replace(a.out)

    for i in range(len(rows), a.n):
        s = samples[i]
        layer, p, key, _ = space[s["pass_slot"]]
        x = pkg["images"][s["image"]:s["image"] + 1]
        up = fp.Upset(pe_r=s["r"], pe_c=s["c"], reg=s["reg"], bit=s["bit"], cycle=s["cycle"])
        out = chain.chain_numpy(pkg, x, gemm=make_hook(chunks, a.df, a.pe, board, layer, key, up, a.pl_layers))
        fail = int(int(np.argmax(out["logits"][0])) != int(golden_cls[s["image"]]))
        rows.append({"i": i, "layer": layer, "p": p, "r": s["r"], "c": s["c"], "reg": s["reg"], "bit": s["bit"],
                     "cycle": s["cycle"], "image": s["image"], "fail": fail})
        if (i + 1) % a.checkpoint == 0:
            save()
    save()
    print(json.dumps(dict(head, summary=summary(rows, space_size, spent + time.time() - t0)), indent=1))


if __name__ == "__main__":
    main()
