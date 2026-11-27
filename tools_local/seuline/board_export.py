#!/usr/bin/env python3
"""Board package of one network: the integer chain the exact engine judges with, as numpy arrays.

    python board_export.py --model-name lenet5 --model-module ... --checkpoint ... --dataset ... \\
        --dataset-name mnist --calib ... --pass-maps 8:<T_maps>[,16:<T_maps>,32:<T_maps>] \\
        [--avgpool-rail input --avgpool-range R] --out <dir>

Writes ``board_<model>.npz`` (``phase2/seuline/board_chain.load_package``), ``README_<model>.md``
and ``gate_<model>.json``. The package holds the INT8 weights and integer biases of every GEMM,
the operand steps sa, sw and the requantizer steps, the op list of the whole network (the graph
the judge runs, cut at the input), the judge's image pool as INT8 network inputs with dataset
indices and labels, the pass table of every layer, dataflow and array size from the T_maps, and
golden values of the fx chain (``rtlsfi.Chain``) for the first images of the pool.

The gate runs ``board_chain.chain_numpy`` from the written file on those images and requires,
against the fx chain, every per-GEMM INT8 operand code and INT32 sum identical, the same argmax
and logits within 1e-9 (relative); the A matrices equal to ``phase1.conv2d.im2col`` (what rtlsfi
tiles); and the ``gemm`` hook path equal to the default path. The run exits 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def _json_p(p: dict) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items() if k not in ("weight", "bias")}


def golden(chain, prog, X, n: int, chunk: int = 200):
    """Per-GEMM operand codes, sums (bias excluded, batch x M x N) and logits of the fx chain, first ``n`` images."""
    import torch.fx as fx

    ch = chain

    class Interp(fx.Interpreter):
        def call_module(s, target, args, kwargs):
            m = s.fetch_attr(target)
            k = ch.gemm_index.get(target)
            if k is None:
                return m(*args, **kwargs)
            xq = ch.q(args[0], ch.sa[k])
            out = m(xq) * (ch.sa[k] * ch.sw[k])
            s.rec[k] = (xq, out)
            return out if k == ch.n - 1 else ch.q(out, ch.req[k]) * ch.req[k]

    codes = [[] for _ in range(ch.n)]
    sums = [[] for _ in range(ch.n)]
    logits = []
    with torch.no_grad():
        for a in range(0, n, chunk):
            it = Interp(prog.gm)
            it.rec = {}
            logits.append(it.run(X[a:a + chunk].double()).numpy())
            for k in range(ch.n):
                xq, out = it.rec[k]
                codes[k].append(xq.numpy().astype(np.int8))
                o = out.numpy()
                o = o.reshape(o.shape[0], o.shape[1], -1).transpose(0, 2, 1) if o.ndim == 4 else o[:, None, :]
                b = 0 if ch.qb[k] is None else ch.qb[k].numpy()[None, None, :]
                sums[k].append((np.rint(o / (ch.sa[k] * ch.sw[k])) - b).astype(np.int64))
    return [np.concatenate(c) for c in codes], [np.concatenate(s) for s in sums], np.concatenate(logits)


def pass_tables(tmap_root: str, model: str, n_layers: int, R: int, C: int):
    from phase1.algorithm2.pass_resolver import PassCoords, PassMap
    from phase1.profiling.tmap import TMap

    arrays, info = {}, {}
    for df in ("IS", "OS", "WS"):
        rows_df = {"chunk": [], "M": [], "K": [], "N": [], "n_passes": [], "m_chunk_size": [], "n_chunk_size": [],
                   "k_chunk_size": [], "pass_cycle_counts": []}
        for l in range(n_layers):
            t = TMap.from_json(sorted(Path(tmap_root, f"{model}_{df}_PE{R}x{C}").glob(f"L{l:02d}_*.json.gz"))[0])
            pm = PassMap.from_tmap_meta(t.meta, df, R, C)
            rows = []
            for p in range(pm.n_passes):
                m, k, n = pm._unpack_pass_idx(p)
                mo, no = pm.tile_offset(PassCoords(pass_idx=p, m_chunk_idx=m, k_tile=k, n_tile=n, local_cycle=0))
                rows.append((m, k, n, mo, no))
            arrays[f"passes_PE{R}_{df}_{l}"] = np.asarray(rows, np.int32)
            chunk = {"WS": pm.m_chunk_size, "IS": pm.n_chunk_size, "OS": pm.k_chunk_size}[df]
            for key, val in (("chunk", int(chunk)), ("M", int(t.meta["gemm_M"])), ("K", int(t.meta.get("gemm_K", -1))),
                             ("N", int(t.meta["gemm_N"])), ("n_passes", int(pm.n_passes)),
                             ("m_chunk_size", int(pm.m_chunk_size)), ("n_chunk_size", int(pm.n_chunk_size)),
                             ("k_chunk_size", int(pm.k_chunk_size)),
                             ("pass_cycle_counts", [int(c) for c in t.meta["pass_cycle_counts"]])):
                rows_df[key].append(val)
        info[df] = rows_df
    return arrays, info


README = """# Board package: {model}

Written by tools_local/seuline/board_export.py (commit {commit}). Load with
`board_chain.load_package("board_{model}.npz")`; run with `board_chain.chain_numpy(pkg, x_int8, gemm=None)`
(phase2_upset_evaluation/phase2/seuline/board_chain.py, numpy only). Gate result: gate_{model}.json.

## The integer network (the exact engine's judge)
- GEMM k reads `codes = clip(rint(v / sa[k]), -128, 127)` (GEMM 0 reads the INT8 input `images`),
  forms A (M x K, im2col: row m = oh*W_out + ow, K order c_in, kh, kw; one row for a linear layer) and
  B = w{{k}}.reshape(C_out, K).T (K x N), takes S = A @ B (INT32; or `gemm(k, A, B)`), adds `b{{k}}`
  (integer, units of sa[k]*sw[k]) and writes `(S + b) * sa[k] * sw[k]`; every GEMM but the last
  requantizes, `clip(rint(. / req[k]), -128, 127) * req[k]`. The last GEMM's output is the logits.
- ReLU, pooling, flatten and skip adds act on the dequantized values. rint = round half to even.
- The array computes only S (no bias); bias and requantizer are post-array.
- A flip fails when the argmax of the logits differs from the clean argmax of the same image.
- chain_numpy returns `logits`, `acts` (per GEMM, the INT8 codes it READS), `gemm_inputs` ((A, B) per GEMM),
  `sums` (per GEMM, INT32 S, batch x M x N).

## Images
- `images`: the judge's image pool (clean-correct test images of the float twin) as INT8 network inputs,
  pool order; `image_index` (dataset index), `labels`. A sample's `image` field indexes this pool.
- `golden_acts[k]` and `golden_logits` for the first {g} images; `golden_sums[k]` for the first {gs}.

## Passes (meta["dataflows"][PE][DF], per layer)
- `chunk` (WS m_chunk_size, IS n_chunk_size, OS k_chunk_size), M, N, n_passes, the three chunk sizes and
  the pass cycle counts (= tile length + R + C; cycle_idx 0 reset, 1 load/clear, k + 2 compute edge k).
- `passes_PE<R>_<DF>_<l>[p] = (m_chunk, k_tile, n_tile, m_off, n_off)` in PassMap._unpack_pass_idx order
  (WS m,k,n; IS n,m,k; OS m,n,k). Tiles as phase1.algorithm2.golden_cache.LayerData.tile_for_pass_{{ws,is,os}}
  (zero padding). Output-tile entry (i, j) is GEMM cell (m_off + i, n_off + j), valid when m < M and n < N.

## Samples (acepop8 / acegate8 npz under runs/<date>/acepop_<job>/<model>_<DF>/)
- acepop8 row: p (pass), k (compute edge; RTL INJECT_CYCLE = k + 2), r, c (PE), reg (0 input, 1 weight,
  2 accumulator = mfault m0, m1, m2), image, fail_exact (bit b set: the flip of bit b fails on this network;
  operand flips XOR the stored value, bits 0..7; accumulator bits 0..31), fail_f2 (float twin, record only).
- acegate8 row (load / clear cycle, cycle_idx 1): the held register of the dataflow (WS weight, IS input,
  OS accumulator). The injector loads or clears that register at cycle_idx 1 and drops its mask; the upset
  is a flip of the stationary operand in the tile (WS b[r, c], IS a[r, c]) or, under OS, the tile output
  (r, c) moved by +2^b (wrap32). A board injector that XORs at a posedge cannot reach this stratum;
  exclude it from the replay.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    for a in ("--model-name", "--model-module", "--checkpoint", "--dataset", "--dataset-name", "--calib",
              "--pass-maps", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--avgpool-rail", choices=["consumer", "input"], default="consumer")
    ap.add_argument("--avgpool-range", type=float, default=None)
    ap.add_argument("--gate-images", type=int, default=1000)
    ap.add_argument("--sum-images", type=int, default=100)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase2_upset_evaluation"))
    from phase1.conv2d import im2col as im2col_phase1
    from phase2.dataset import make_image_dataset
    from phase2.float_twin import to_float_twin
    from phase2.model_io import load_model
    from phase2.seuline import board_chain
    from phase2.seuline.graph import INPUT, build_program
    from phase2.seuline.rtlsfi import Chain

    torch.set_num_threads(1)
    twin, _ = to_float_twin(load_model(a.model_module, a.checkpoint))
    twin.eval()
    ds = make_image_dataset(a.dataset_name, a.dataset, split="test", device="cpu")
    ds.restrict_to_clean_correct(twin)
    idx = np.asarray(ds._indices)
    items = [ds._ds[int(i)] for i in idx]
    X = torch.stack([x for x, _y in items]).float()
    y = np.array([int(t) for _x, t in items])
    chain = Chain(twin, json.loads(Path(a.calib).read_text()), 0, X[:512], a.avgpool_rail, a.avgpool_range)
    prog = build_program(chain.qmodel, INPUT, dtype=torch.float64)
    if prog.consts:
        raise SystemExit("the network reads a value that does not depend on its input")
    first = [o for o in prog.ops if 0 in o.ins]
    if len(first) != 1 or first[0].p.get("gemm") != 0:
        raise SystemExit("the input does not feed GEMM 0 alone; the INT8 input is not defined")
    n = chain.n
    meta = {"model": a.model_name, "n_gemm": n, "names": chain.names, "sa": chain.sa, "sw": chain.sw,
            "req": [chain.req.get(k) for k in range(n)], "n_slots": prog.n_slots, "out_slot": prog.out_slot,
            "input_shape": list(X.shape[1:]), "avgpool_rail": a.avgpool_rail, "avgpool_range": a.avgpool_range,
            "ops": [{"kind": o.kind, "ins": list(o.ins), "out": o.out, "p": _json_p(o.p),
                     **({"gemm": o.p["gemm"]} if "gemm" in o.p else {})} for o in prog.ops],
            "dataflows": {}}
    arrays = {}
    for k in range(n):
        arrays[f"w{k}"] = chain.qw[k].numpy().astype(np.int8)
        if chain.qb[k] is not None:
            arrays[f"b{k}"] = chain.qb[k].numpy().astype(np.int64)
    x8 = chain.q(X.double(), chain.sa[0]).numpy().astype(np.int8)
    arrays.update(images=x8, image_index=idx.astype(np.int64), labels=y.astype(np.int64))
    G = min(a.gate_images, len(X))
    codes, sums, logits = golden(chain, prog, X, G)
    for k in range(n):
        arrays[f"golden_acts_{k}"] = codes[k]
        arrays[f"golden_sums_{k}"] = sums[k][:a.sum_images].astype(np.int32)
    arrays["golden_logits"] = logits
    for spec in a.pass_maps.split(","):
        pe, root = spec.split(":", 1)
        pt, info = pass_tables(root, a.model_name, n, int(pe), int(pe))
        for df in info:
            info[df]["K"] = [int(np.prod(chain.qw[k].shape[1:])) for k in range(n)]
        arrays.update(pt)
        meta["dataflows"][pe] = info
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"board_{a.model_name}.npz"
    np.savez_compressed(path, meta_json=np.array(json.dumps(meta)), **arrays)

    pkg = board_chain.load_package(str(path))
    bad = {"codes": [0] * n, "sums": [0] * n, "im2col": [0] * n}
    argmax_bad, gap = 0, 0.0
    for s in range(0, G, 50):
        e = min(G, s + 50)
        r = board_chain.chain_numpy(pkg, x8[s:e])
        for k in range(n):
            ax = tuple(range(1, codes[k].ndim))
            bad["codes"][k] += int((r["acts"][k] != codes[k][s:e]).any(axis=ax).sum())
            bad["sums"][k] += int((r["sums"][k] != sums[k][s:e]).any(axis=(1, 2)).sum())
            if s == 0 and codes[k].ndim == 4:
                mod = chain.qmodel.get_submodule(chain.names[k])
                kh, kw = mod.kernel_size
                for i in range(min(5, e - s)):
                    ref = im2col_phase1(r["acts"][k][i:i + 1], kh, kw, *mod.stride, *mod.padding).T
                    bad["im2col"][k] += int(not np.array_equal(ref.astype(np.int64),
                                                               r["gemm_inputs"][k][0][i].astype(np.int64)))
        argmax_bad += int((r["logits"].argmax(1) != logits[s:e].argmax(1)).sum())
        gap = max(gap, float((np.abs(r["logits"] - logits[s:e]) / (1.0 + np.abs(logits[s:e]).max())).max()))
    hook = board_chain.chain_numpy(pkg, x8[:20], gemm=lambda k, A, B: A.astype(np.int64) @ B.astype(np.int64))
    base = board_chain.chain_numpy(pkg, x8[:20])
    hook_ok = bool(np.array_equal(hook["logits"], base["logits"]))
    ok = (not any(bad["codes"]) and not any(bad["sums"]) and not any(bad["im2col"]) and argmax_bad == 0
          and gap <= 1e-9 and hook_ok)
    commit = os.environ.get("GIT_COMMIT") or subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                            text=True).stdout.strip()
    rep = {"model": a.model_name, "commit": commit, "gate_images": G, "pool_images": int(len(X)),
           "images_with_code_mismatch_per_gemm": bad["codes"], "images_with_sum_mismatch_per_gemm": bad["sums"],
           "im2col_mismatch_per_gemm_first5": bad["im2col"], "argmax_mismatch": argmax_bad,
           "max_rel_logit_gap": gap, "gemm_hook_equals_default": hook_ok,
           "int8_chain_accuracy_on_gate_images": float((logits.argmax(1) == y[:G]).mean()), "passed": ok,
           "package_bytes": path.stat().st_size}
    (out / f"gate_{a.model_name}.json").write_text(json.dumps(rep, indent=1))
    (out / f"README_{a.model_name}.md").write_text(README.format(model=a.model_name, commit=commit[:10], g=G,
                                                                  gs=min(a.sum_images, G)))
    print(json.dumps(rep))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
