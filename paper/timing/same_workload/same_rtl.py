"""The upsets that Stage 2 judged, replayed on the RTL of the array under Verilator.

For one layer of one configuration, every bit of every register-cycle of the run8 and gate8 samples of a Stage 2
timing run is injected into the struck pass, and an upset that changes the tile resumes the INT8 chain from the
layer. The classes of fv_mc are used unchanged; only the loop is restated, to keep one timer per step. The verdicts
are compared bit by bit with the ones Stage 2 stored, which is what makes this the same workload.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np

VLT_BIN = os.environ["VLT_BIN"]
real_run = subprocess.run


def run(cmd, **kw):
    if cmd[0] == "iverilog":
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    if cmd[0] == "vvp":
        return real_run([VLT_BIN, *cmd[3:]], **kw)
    return real_run(cmd, **kw)


subprocess.run = run
sys.path.insert(0, os.environ["FV_MC_DIR"])
import fv_mc as m  # noqa: E402

PE, ACC = 8, 32


def load_rows(path, kind):
    z = np.load(path)
    n = len(z["p"])
    if kind == "run":
        reg, cycle = z["reg"].astype(np.int64), z["k"].astype(np.int64) + 2
    else:
        # the RTL loads or clears the held register at cycle 1 and ignores the mask there; a flip at the first compute
        # edge, cycle 2, holds the same wrong value for the whole pass
        reg, cycle = np.full(n, int(z["held_register"]), np.int64), np.full(n, 2, np.int64)
    return {"image": z["image"].astype(np.int64), "p": z["p"].astype(np.int64), "r": z["r"].astype(np.int64),
            "c": z["c"].astype(np.int64), "reg": reg, "cycle": cycle, "fail": z["fail_exact"].astype(np.int64)}


class Replay:
    def __init__(self, a):
        t0 = time.perf_counter()
        m.fp.set_acc_bits(ACC)
        self.bc = m.load_chain_module(m.FV_ROOT / "host" / "board_chain.py")
        self.pkg = self.bc.load_package(a.pkg)
        self.chain = m.Chain(self.bc, self.pkg)
        self.chunks = m.df_meta(self.pkg, PE, a.df)["chunk"]
        self.rtl = m.Rtl(a.work, a.df, PE, ACC)
        self.df, self.layer, self.batch = a.df, a.layer, a.batch
        self.lp = None
        self.setup_s = time.perf_counter() - t0

    def finish(self, batch, rows, states, T, res):
        t = time.perf_counter()
        outs = self.rtl.run([b for _q, _bit, b in batch])
        T["run"] += time.perf_counter() - t
        for (q, bit, blk), got in zip(batch, outs):
            t = time.perf_counter()
            st = states[int(rows["image"][q])]
            ref = blk[0].astype(np.int32) @ blk[1].astype(np.int32)
            D = got.astype(np.int64) - ref
            ch = bool(D.any())
            T["post"] += time.perf_counter() - t
            res["bits"] += 1
            fail = 0
            if ch:
                res["changed"] += 1
                t = time.perf_counter()
                S_new = self.lp.add_delta(st["S"][self.layer], int(rows["p"][q]), D)
                logits = self.chain.resume(st, self.layer, S_new)
                T["resume"] += time.perf_counter() - t
                fail = int(np.argmax(logits[0]) != st["cls"])
            expected = (int(rows["fail"][q]) >> bit) & 1
            res["fail_rtl"] += fail
            res["fail_stage2"] += expected
            res["mismatch"] += int(fail != expected)

    def replay(self, rows):
        T = dict(forward=0.0, prep=0.0, run=0.0, post=0.0, resume=0.0)
        res = dict(samples=len(rows["p"]), bits=0, changed=0, fail_rtl=0, fail_stage2=0, mismatch=0, n_forward=0)
        sim0 = self.rtl.seconds
        states, apad, pending = {}, {}, []
        for q in np.argsort(rows["image"], kind="stable"):
            q = int(q)
            img = int(rows["image"][q])
            if img not in states:
                if not pending:
                    states.clear()
                    apad.clear()
                t = time.perf_counter()
                states[img] = self.chain.forward(self.pkg["images"][img:img + 1])
                T["forward"] += time.perf_counter() - t
                res["n_forward"] += 1
            st = states[img]
            t = time.perf_counter()
            if self.lp is None:
                self.lp = m.LayerPasses(self.df, st["A"][self.layer].shape, self.chain.Bi[self.layer], PE, PE,
                                        int(self.chunks[self.layer]))
            if img not in apad:
                apad[img] = self.lp.pad_a(st["A"][self.layer])
            A_sub, B_sub = self.lp.operands(apad[img], int(rows["p"][q]))
            reg = int(rows["reg"][q])
            for bit in range(m.fp.REG_BITS[reg]):
                up = m.fp.Upset(pe_r=int(rows["r"][q]), pe_c=int(rows["c"][q]), reg=reg, bit=bit,
                                cycle=int(rows["cycle"][q]))
                pending.append((q, bit, (A_sub, B_sub, up, 0)))
            T["prep"] += time.perf_counter() - t
            if len(pending) >= self.batch:
                self.finish(pending, rows, states, T, res)
                pending = []
        if pending:
            self.finish(pending, rows, states, T, res)
        res.update({f"s_{k}": v for k, v in T.items()})
        res["s_sim"] = self.rtl.seconds - sim0
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True, type=Path)
    ap.add_argument("--df", required=True)
    ap.add_argument("--layer", required=True, type=int)
    ap.add_argument("--run-npz", required=True, type=Path)
    ap.add_argument("--gate-npz", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--batch", type=int, default=400)
    a = ap.parse_args()
    t0 = time.perf_counter()
    R = Replay(a)
    n_images = len(R.pkg["images"])
    report = {"df": a.df, "layer": a.layer, "node": socket.gethostname(), "n_images": n_images, "setup_s": R.setup_s}
    for kind, path in (("run", a.run_npz), ("gate", a.gate_npz)):
        rows = load_rows(path, kind)
        if rows["image"].max() >= n_images:
            raise SystemExit(f"image {rows['image'].max()} outside the package pool of {n_images}")
        report[kind] = R.replay(rows)
    report["total_s"] = time.perf_counter() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
