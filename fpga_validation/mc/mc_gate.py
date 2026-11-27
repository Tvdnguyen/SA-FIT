"""Gates of the Monte Carlo flow (Speed or the lab host only; never the Mac).

G1  tb_fv_mc (fv_core without the bus) returns, pass for pass, the output of tb_fv
    (fv_top driven by the AXI program of fv_pack, the testbench of Gate 15), with
    and without upsets, under WS, IS and OS at the widths of the campaigns.
G2  LayerPasses.operands and add_delta equal fv_gemm.passes and fv_gemm.gemm on
    every layer of every package, for passes drawn at random.
G3  Chain.forward equals board_chain.chain_numpy, and Chain.resume equals
    chain_numpy with a GEMM hook that returns the changed sum (logits compared
    with ==, classes equal).
G4  the arrays in which the board packages (2026-10-22) and the packages of the
    framework's commit (2026-10-23) differ.

python mc_gate.py --pkgs a.npz,b.npz,... --board-pkgs ... --judge-pkgs ... --out gate.json
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(HERE))

import fv_gemm as fg  # noqa: E402
import fv_pack as fp  # noqa: E402
from fv_mc import DF_CODE, Chain, LayerPasses, Rtl, load_chain_module  # noqa: E402
from fv_replay import df_meta  # noqa: E402


def axi_tb(work: Path, df: str, pe: int, acc_bits: int) -> Path:
    p1 = Path(os.environ.get("PHASE1_ROOT", FV_ROOT.parent / "phase1_fault_library"))
    pe_dir = p1 / "rtl" / "pe"
    src = [pe_dir / "pe_mul_exact.v", pe_dir / "pe_ws_mfault.v", pe_dir / "pe_is_mfault.v", pe_dir / "pe_os_mfault.v",
           FV_ROOT / "rtl" / "fv_array.v", FV_ROOT / "rtl" / "fv_core.v", FV_ROOT / "rtl" / "fv_top.v",
           FV_ROOT / "tb" / "tb_fv.v"]
    work.mkdir(parents=True, exist_ok=True)
    sim = work / "sim_axi"
    cmd = ["iverilog", "-g2012", "-o", str(sim), "-s", "tb_fv", "-P", f"tb_fv.DF={DF_CODE[df]}",
           "-P", f"tb_fv.PE_ROWS={pe}", "-P", f"tb_fv.PE_COLS={pe}", "-P", "tb_fv.DEPTH=512",
           "-P", f"tb_fv.ACC_BITS={acc_bits}", *map(str, src)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(r.stdout + r.stderr)
    return sim


def run_axi(sim: Path, work: Path, df: str, pe: int, blocks):
    ops, meta = [], []
    for A, B, up, _ in blocks:
        ops += fp.program(df, A, B, pe, pe, up)
        meta.append(fp.tile_length(df, A, B))
    fp.write_program_file(work / "fv_prog.txt", ops)
    r = subprocess.run(["vvp", "-n", str(sim), "+PROG=fv_prog.txt"], cwd=work, capture_output=True, text=True,
                       timeout=7200)
    if r.returncode != 0 or "FV_DONE" not in r.stdout or "ERROR" in r.stdout:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    words = [int(x, 16) for x in (work / "fv_out.txt").read_text().split()]
    outs, at = [], 0
    for length in meta:
        n = len(fp.output_addresses(df, pe, pe, length))
        outs.append(fp.unpack_output(df, words[at:at + n], pe, pe, length))
        at += n
    return outs


def random_blocks(df: str, pe: int, acc_bits: int, n: int, rng):
    fp.set_acc_bits(acc_bits)
    W = (8, 8, acc_bits)
    blocks = []
    for i in range(n):
        length = int(rng.integers(8, 65))
        if df == "WS":
            A = rng.integers(-128, 128, (length, pe)).astype(np.int8)
            B = rng.integers(-128, 128, (pe, pe)).astype(np.int8)
        elif df == "IS":
            A = rng.integers(-128, 128, (pe, pe)).astype(np.int8)
            B = rng.integers(-128, 128, (pe, length)).astype(np.int8)
        else:
            A = rng.integers(-128, 128, (pe, length)).astype(np.int8)
            B = rng.integers(-128, 128, (length, pe)).astype(np.int8)
        if i % 8 == 0:
            up = None
        else:
            reg = int(rng.integers(0, 3))
            up = fp.Upset(pe_r=int(rng.integers(0, pe)), pe_c=int(rng.integers(0, pe)), reg=reg,
                          bit=int(rng.integers(0, W[reg])), cycle=int(rng.integers(1, length + 2 * pe)))
        blocks.append((A, B, up, 0))
    return blocks


def g1(work: Path, pe: int, n: int, seed: int) -> dict:
    rep = {}
    rng = np.random.default_rng(seed)
    for df, widths in (("WS", (19, 32)), ("IS", (19, 32)), ("OS", (22, 32))):
        for w in widths:
            wk = work / f"g1_{df}_{w}"
            blocks = random_blocks(df, pe, w, n, rng)
            t0 = time.time()
            ref = run_axi(axi_tb(wk, df, pe, w), wk, df, pe, blocks)
            t_axi = time.time() - t0
            rtl = Rtl(wk / "mc", df, pe, w)
            t0 = time.time()
            got = rtl.run(blocks)
            t_mc = time.time() - t0
            bad = [i for i, (x, y) in enumerate(zip(ref, got)) if not np.array_equal(x, y)]
            clean_bad = [i for i, (b, y) in enumerate(zip(blocks, got)) if b[2] is None and not np.array_equal(
                y, b[0].astype(np.int32) @ b[1].astype(np.int32))]
            changed = sum(int(b[2] is not None and not np.array_equal(
                y, b[0].astype(np.int32) @ b[1].astype(np.int32))) for b, y in zip(blocks, got))
            rep[f"{df}_{w}"] = {"passes": n, "mismatch": bad[:10], "n_mismatch": len(bad),
                                "clean_mismatch": clean_bad[:10], "upsets_that_change_the_tile": changed,
                                "seconds_axi": round(t_axi, 2), "seconds_mc": round(t_mc, 2)}
            print("G1", df, w, rep[f"{df}_{w}"], flush=True)
    return rep


def g2_g3(pkg_path: Path, bc, pe: int, dfs, n_img: int, seed: int) -> dict:
    pkg = bc.load_package(pkg_path)
    chain = Chain(bc, pkg)
    rng = np.random.default_rng(seed)
    rep = {"pkg": str(pkg_path), "g2_bad": [], "g3_bad": [], "g2_checked": 0, "g3_checked": 0}
    imgs = rng.choice(len(pkg["images"]), size=n_img, replace=False)
    for i in imgs:
        x = pkg["images"][i:i + 1]
        ref = bc.chain_numpy(pkg, x)
        st = chain.forward(x)
        rep["g3_checked"] += 1
        if not np.array_equal(st["logits"], ref["logits"]):
            rep["g3_bad"].append(f"forward image {i}")
        for k in range(pkg["meta"]["n_gemm"]):
            A, B = ref["gemm_inputs"][k]
            if not np.array_equal(st["A"][k], A[0]) or not np.array_equal(st["S"][k], ref["sums"][k][0].astype(np.int64)):
                rep["g3_bad"].append(f"state image {i} gemm {k}")
            # a changed sum: a few cells moved by +-2^b
            S2 = st["S"][k].copy()
            for _ in range(3):
                m, nn = int(rng.integers(0, S2.shape[0])), int(rng.integers(0, S2.shape[1]))
                S2[m, nn] += int(rng.choice([-1, 1])) * (1 << int(rng.integers(0, 31)))
            got = chain.resume(st, k, S2)

            def hook(kk, Ai, Bi, k=k, S2=S2):
                if kk == k:
                    return S2
                return Ai.astype(np.int64) @ Bi.astype(np.int64)
            want = bc.chain_numpy(pkg, x, gemm=hook)["logits"]
            rep["g3_checked"] += 1
            if not np.array_equal(got, want):
                rep["g3_bad"].append(f"resume image {i} gemm {k}")
            if not np.array_equal(chain.resume(st, k, st["S"][k]), st["logits"]):
                rep["g3_bad"].append(f"resume-clean image {i} gemm {k}")
            for df in dfs:
                chunk = int(df_meta(pkg, pe, df)["chunk"][k])
                lp = LayerPasses(df, A[0].shape, B, pe, pe, chunk)
                Ap = lp.pad_a(A[0])
                allp = list(fg.passes(df, A[0], B, pe, pe, chunk))
                if len(allp) != len(lp.keys):
                    rep["g2_bad"].append(f"{df} gemm {k}: pass count")
                    continue
                for p in rng.choice(len(allp), size=min(40, len(allp)), replace=False):
                    key, As, Bs, pl = allp[p]
                    a2, b2 = lp.operands(Ap, int(p))
                    rep["g2_checked"] += 1
                    if key != lp.keys[p] or pl != lp.place[p] or not np.array_equal(As, a2) or not np.array_equal(Bs, b2):
                        rep["g2_bad"].append(f"{df} image {i} gemm {k} pass {p}: operands")
                        continue
                    # the change of one pass's tile, through fv_gemm.gemm and through add_delta
                    D = np.zeros((As.astype(np.int32) @ Bs.astype(np.int32)).shape, np.int64)
                    D.flat[int(rng.integers(0, D.size))] = int(rng.choice([-1, 1])) * (1 << int(rng.integers(0, 20)))

                    class Be:
                        def run(self, df_, a_, b_, r_, c_, up=None, D=D):
                            o = a_.astype(np.int64) @ b_.astype(np.int64)
                            return (o + (D if up is not None else 0)).astype(np.int32)
                    C = fg.gemm(df, A[0], B, pe, pe, Be(), chunk=chunk, upset_at=(key, fp.Upset(0, 0, 0, 0, 1)))
                    mine = lp.add_delta(ref["sums"][k][0].astype(np.int64), int(p), D)
                    mine = ((mine + (1 << 31)) % (1 << 32)) - (1 << 31)
                    if not np.array_equal(C.astype(np.int64), mine):
                        rep["g2_bad"].append(f"{df} image {i} gemm {k} pass {p}: placement")
    print("G2/G3", pkg_path.name, {k: (v if not isinstance(v, list) else len(v)) for k, v in rep.items()}, flush=True)
    return rep


def g4(a_path: Path, b_path: Path) -> dict:
    a, b = np.load(a_path, allow_pickle=False), np.load(b_path, allow_pickle=False)
    ka, kb = set(a.files), set(b.files)
    diff = {"only_board": sorted(ka - kb), "only_judge": sorted(kb - ka), "differ": [], "same": 0}
    for k in sorted(ka & kb):
        x, y = a[k], b[k]
        if k == "meta_json":
            ma, mb = json.loads(str(x)), json.loads(str(y))
            keys = sorted(set(ma) | set(mb))
            dk = [kk for kk in keys if ma.get(kk) != mb.get(kk)]
            if dk:
                diff["differ"].append(f"meta: {dk}")
            else:
                diff["same"] += 1
        elif x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y):
            diff["differ"].append(f"{k} {x.dtype}{list(x.shape)} vs {y.dtype}{list(y.shape)}")
        else:
            diff["same"] += 1
    print("G4", a_path.name, diff, flush=True)
    return diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkgs", default="", help="comma list of packages for G2/G3")
    ap.add_argument("--dfs", default="WS,IS,OS")
    ap.add_argument("--board-pkgs", default="", help="G4: comma list, paired with --judge-pkgs")
    ap.add_argument("--judge-pkgs", default="")
    ap.add_argument("--g1-passes", type=int, default=96)
    ap.add_argument("--images", type=int, default=6)
    ap.add_argument("--pe", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--skip-g1", action="store_true")
    ap.add_argument("--work", type=Path, default=Path("gate_work"))
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    bc = load_chain_module(FV_ROOT / "host" / "board_chain.py")
    rep = {"started": time.strftime("%FT%T")}
    ok = True
    if not a.skip_g1:
        rep["G1"] = g1(a.work, a.pe, a.g1_passes, a.seed)
        ok &= all(v["n_mismatch"] == 0 and not v["clean_mismatch"] for v in rep["G1"].values())
    rep["G2G3"] = []
    for p in [s for s in a.pkgs.split(",") if s]:
        fp.set_acc_bits(32)
        r = g2_g3(Path(p), bc, a.pe, a.dfs.split(","), a.images, a.seed)
        rep["G2G3"].append(r)
        ok &= not r["g2_bad"] and not r["g3_bad"]
    rep["G4"] = [g4(Path(x), Path(y)) for x, y in zip([s for s in a.board_pkgs.split(",") if s],
                                                      [s for s in a.judge_pkgs.split(",") if s])]
    rep["passed"] = bool(ok)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=str))
    print("PASSED" if ok else "FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
