"""Inference and single-bit fault replay on the PYNQ-Z2 (steps F2 and F3 of the validation plan).

Every GEMM of the network runs on the fv_core array in the programmable logic,
tiled pass for pass as the simulation drivers do (fv_gemm). The rest of the
INT8 chain (bias, scales, requantizer, activation, pooling, skip additions)
runs on the ARM in the pure-numpy reference of the chain (board_chain.py,
gated bit for bit against the chain that judges the exact evaluation).

  clean   images of the package: every GEMM input, every INT32 sum available
          and the class must equal the package's golden values (step F2)
  replay  for every sample of a replay set: inject the sample's bit into its
          register, PE, pass and cycle, run the inference, and record whether
          the class changes; compare with the exact verdict (step F3)

python fv_replay.py --bit fv_is.bit --pkg board_lenet5.npz --df IS --mode clean --out clean_lenet5_IS.json
python fv_replay.py --bit fv_is.bit --pkg board_lenet5.npz --df IS --mode replay \
       --replay replay_lenet5_IS_PE8.npz --out replay_lenet5_IS.json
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

BASE, SPAN = 0x43C00000, 0x200000
DF_CODE = {"WS": 0, "IS": 1, "OS": 2}


def open_board(bitfile: str, df: str, rows: int, cols: int, acc_bits: int = 32):
    from pynq import MMIO, Overlay  # only on the board
    Overlay(bitfile)
    mmio = MMIO(BASE, SPAN)
    info = mmio.read(fp.R_INFO * 4)
    want = (0xF5 << 24) | ((0 if acc_bits == 32 else acc_bits) << 18) | (DF_CODE[df] << 16) | (cols << 8) | rows
    if info != want:
        raise RuntimeError(f"INFO register {info:#010x}, expected {want:#010x} for {df} {rows}x{cols}, {acc_bits}-bit accumulator")
    return fg.BoardBackend(mmio)


def df_meta(pkg, pe: int, df: str) -> dict:
    d = pkg["meta"]["dataflows"]
    d = d.get(pe, d.get(str(pe)))
    return d[df]


def check_pass_table(pkg, pe, df, layer, A, B, chunk):
    """The package's pass table (PassMap order) must be fv_gemm's enumeration."""
    table = pkg[f"passes_PE{pe}_{df}_{layer}"]
    mine = [k for k, *_ in fg.passes(df, A, B, pe, pe, chunk)]
    if len(mine) != len(table):
        raise RuntimeError(f"layer {layer}: {len(mine)} passes here, {len(table)} in the package")
    for p, (k, row) in enumerate(zip(mine, table)):
        if (k.m, k.k, k.n) != (int(row[0]), int(row[1]), int(row[2])):
            raise RuntimeError(f"layer {layer} pass {p}: {k} here, {tuple(row[:3])} in the package")
    return mine


def make_hook(chunks, df, pe, backend, upset_layer=None, upset_key=None, upset=None, scope="all"):
    """GEMM hook with one upset in one pass of one layer. scope: 'all' every pass of every
    layer on the array; 'struck' every pass of the struck layer; 'pass' the struck pass only
    (the other passes exact in numpy, as Gates 15 and 16 allow for a dry run)."""
    def gemm(layer, A, B):
        at = (upset_key, upset) if layer == upset_layer else None
        if scope == "all" or (layer == upset_layer and scope == "struck"):
            be, other = backend, None
        elif layer == upset_layer and scope == "pass":
            be, other = backend, fg.NumpyBackend()
        else:
            be, other = fg.NumpyBackend(), None
        return fg.gemm(df, np.asarray(A, np.int8), np.asarray(B, np.int8), pe, pe, be,
                       chunk=int(chunks[layer]), upset_at=at, other_backend=other)
    return gemm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", default="", help="bitstream (board backend)")
    ap.add_argument("--pkg", required=True, type=Path)
    ap.add_argument("--chain", default="board_chain.py", help="pure-numpy chain module beside this file")
    ap.add_argument("--df", required=True, choices=list(DF_CODE))
    ap.add_argument("--pe", type=int, default=8)
    ap.add_argument("--acc-bits", type=int, default=32, help="accumulator width of the bitstream")
    ap.add_argument("--mode", required=True, choices=["clean", "replay"])
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--images", type=int, default=1000)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--backend", default="board", choices=["board", "tb"],
                    help="tb: dry run on the RTL of the FPGA design in Icarus Verilog (Speed)")
    ap.add_argument("--pl-layers", default="all", choices=["all", "struck", "pass"],
                    help="struck: only the struck layer on the array; pass: only the struck pass")
    ap.add_argument("--work", type=Path, default=Path("fv_tb_work"))
    a = ap.parse_args()
    fp.set_acc_bits(a.acc_bits)

    spec = importlib.util.spec_from_file_location("board_chain", Path(__file__).with_name(a.chain))
    chain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chain)

    pkg = chain.load_package(a.pkg)
    chunks = df_meta(pkg, a.pe, a.df)["chunk"]
    if a.backend == "board":
        board = open_board(a.bit, a.df, a.pe, a.pe, a.acc_bits)
    else:
        from fv_tb import TbBackend
        board = TbBackend(a.work)
    t0 = time.time()
    report = {"df": a.df, "pe": a.pe, "pkg": str(a.pkg), "bit": a.bit, "mode": a.mode,
              "backend": a.backend, "pl_layers": a.pl_layers}

    if a.mode == "clean":
        n = min(a.images, len(pkg["golden_logits"]))
        n_sums = len(pkg["golden_sums"][0]) if "golden_sums" in pkg else 0
        mism_act = mism_sum = mism_cls = 0
        checked_tables = False
        for i in range(n):
            x = pkg["images"][i:i + 1]
            if not checked_tables:
                ref = chain.chain_numpy(pkg, x)
                for layer, (A, B) in enumerate(ref["gemm_inputs"]):
                    check_pass_table(pkg, a.pe, a.df, layer, A[0], B, int(chunks[layer]))
                checked_tables = True
            out = chain.chain_numpy(pkg, x, gemm=make_hook(chunks, a.df, a.pe, board))
            mism_cls += int(np.argmax(out["logits"][0]) != np.argmax(pkg["golden_logits"][i]))
            mism_act += int(any(not np.array_equal(act[0], g[i])
                                for act, g in zip(out["acts"], pkg["golden_acts"])))
            if i < n_sums:
                mism_sum += int(any(not np.array_equal(s[0], g[i])
                                    for s, g in zip(out["sums"], pkg["golden_sums"])))
        report.update(images=n, activation_mismatches=mism_act, sum_mismatches=mism_sum,
                      sums_checked=min(n, n_sums), class_mismatches=mism_cls,
                      passes=board.passes, seconds=time.time() - t0)
    else:
        rs = np.load(a.replay)
        rows = []
        for i in range(len(rs["image"])):
            layer, p = int(rs["layer"][i]), int(rs["p"][i])
            x = pkg["images"][int(rs["image"][i]):int(rs["image"][i]) + 1]
            clean = chain.chain_numpy(pkg, x)
            A, B = clean["gemm_inputs"][layer]
            keys = check_pass_table(pkg, a.pe, a.df, layer, A[0], B, int(chunks[layer]))
            up = fp.Upset(pe_r=int(rs["r"][i]), pe_c=int(rs["c"][i]), reg=int(rs["reg"][i]),
                          bit=int(rs["bit"][i]), cycle=int(rs["k"][i]) + 2)
            out = chain.chain_numpy(pkg, x, gemm=make_hook(chunks, a.df, a.pe, board, layer, keys[p], up, a.pl_layers))
            fail = int(np.argmax(out["logits"][0]) != np.argmax(clean["logits"][0]))
            rows.append({"i": i, "stratum": int(rs["stratum"][i]), "layer": layer, "p": p,
                         "pe": [up.pe_r, up.pe_c], "reg": up.reg, "bit": up.bit, "cycle": up.cycle,
                         "image": int(rs["image"][i]),
                         "expected_fail": int(rs["expected_fail"][i]), "board_fail": fail})
        agree = {}
        for s in sorted({r["stratum"] for r in rows}):
            sub = [r for r in rows if r["stratum"] == s]
            agree[str(s)] = {"n": len(sub), "agree": sum(r["board_fail"] == r["expected_fail"] for r in sub)}
        report.update(samples=rows, agreement=agree, passes=board.passes, seconds=time.time() - t0)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=1))


if __name__ == "__main__":
    main()
