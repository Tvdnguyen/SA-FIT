"""Stratified fault injection on the PYNQ-Z2 for the FIT that a protection removes and the FIT it leaves.

The strata of fv_mc.py (the RTL Monte Carlo campaign), run on the array in the programmable
logic instead of Icarus Verilog. A sample is one single-bit upset drawn uniformly over a stratum
of the injector's fault space (fv_sfi.fault_space), with an image drawn uniformly from the
package pool, and no use of the library, the population or any verdict of the framework. The
struck pass runs on the array; the other passes and layers are exact in numpy. The sample fails
when the class of the INT8 chain differs from the clean class of the same image.

Modes
  group  the unprotected design (plain bitstream), samples only in the group that a protection
         covers: the passes of the layers of --schedule, or the flip-flops of the PEs of --hset.
         With k failures in n samples of a group of S_G bit-cycles, the group holds F_G = (k/n) S_G
         failing bit-cycles of one inference, the FIT that the protection removes (for a level-2
         layer, without its weight registers, which stay).
  sched  the protected layers executed with redundancy, the array computing every copy. Level 1
         runs the pass twice (the upset in the first run) and a third time, fault-free, when the
         two read-backs differ; level 2 (IS and OS) copies the u rows of output positions of the
         stationary tile into the next u rows, compares the two drains and runs again on a
         mismatch. The stratum counts both runs of a level-1 layer.
  tmr    a TMR bitstream (fv_core_tmr, hardened PEs of --hset): samples only in the flip-flops of
         the hardened PEs, the struck copy (word 11, INJ_COPY) drawn uniformly; the stratum counts
         the three copies.
  pair   the failing samples of earlier campaigns (fv_sfi.py uniform rows, fv_bmc.py group rows, --rows)
         that fall in the protected group, each run again on the protected design: under --schedule
         with the redundancy of sched, under --hset on the TMR bitstream once per copy. Every removed
         failure becomes an observed event on the same upset and image; no rate is estimated.

The sample is fixed by --seed and drawn up front; an interrupted run resumes from its checkpoint
with --resume.

python fv_bmc.py --bit fv_is_acc19.bit --pkg pkg/board_cifar_colt.npz --df IS --acc-bits 19 \
       --mode group --schedule 0:1,3:2,4:2 --n 2000 --seed 1 --out out/bmc_colt_sched10_group.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import fv_pack as fp
from fv_mc import Chain, LayerPasses, draw, load_chain_module, parse_pes, parse_schedule, widths
from fv_replay import DF_CODE, df_meta, open_board
from fv_sfi import clopper_pearson, fault_space

R_INJ_COPY = 11
MODE_CODE = {"group": 0, "sched": 1, "tmr": 2, "pair": 3}


class BoardPasses:
    """One pass on the array of the board, with the struck copy written first on a TMR core."""

    def __init__(self, backend, df: str, pe: int, tmr: bool):
        self.be, self.df, self.pe, self.tmr = backend, df, pe, tmr
        self.passes = 0
        if tmr:
            # a plain fv_core reads word 11 as 0: the core must hold the copy that the host writes
            backend.mmio.write(R_INJ_COPY * 4, 2)
            if backend.mmio.read(R_INJ_COPY * 4) & 3 != 2:
                raise SystemExit(f"word {R_INJ_COPY} does not hold INJ_COPY: not a TMR bitstream")
            backend.mmio.write(R_INJ_COPY * 4, 0)

    def run(self, A_sub, B_sub, up, copy: int = 0):
        if self.tmr:
            self.be.mmio.write(R_INJ_COPY * 4, int(copy) & 3)
        self.passes += 1
        return self.be.run(self.df, A_sub, B_sub, self.pe, self.pe, up).astype(np.int64)


class TbPasses:
    """The same passes on fv_core in Icarus Verilog (fv_mc.Rtl), fv_core_tmr when hardened PEs are given."""

    def __init__(self, work: Path, df: str, pe: int, acc_bits: int, pes=None):
        from fv_mc import Rtl
        mask = sum(1 << q for q in pes) if pes else 0
        self.rtl = Rtl(work, df, pe, acc_bits, hset=mask, tmr=bool(pes))
        self.passes = 0

    def run(self, A_sub, B_sub, up, copy: int = 0):
        self.passes += 1
        return self.rtl.run([(A_sub, B_sub, up, int(copy))])[0].astype(np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", required=True)
    ap.add_argument("--pkg", required=True, type=Path)
    ap.add_argument("--chain", default="board_chain.py")
    ap.add_argument("--df", required=True, choices=list(DF_CODE))
    ap.add_argument("--pe", type=int, default=8)
    ap.add_argument("--acc-bits", type=int, default=32)
    ap.add_argument("--mode", required=True, choices=list(MODE_CODE))
    ap.add_argument("--schedule", default="", help="protected layers 'layer:level,...'")
    ap.add_argument("--hset", default="", help="hardened PEs 'r,c;r,c;...'")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", default="", help="pair: comma list of campaign json files")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--checkpoint", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--backend", default="board", choices=["board", "tb"],
                    help="tb: the same strata on fv_core (fv_core_tmr) in Icarus Verilog, a dry run on Speed")
    ap.add_argument("--work", type=Path, default=Path("bmc_work"))
    ap.add_argument("--info", action="store_true", help="print the strata sizes and stop")
    a = ap.parse_args()
    if bool(a.schedule) == bool(a.hset) or (a.mode == "sched" and not a.schedule) or (a.mode == "tmr" and not a.hset):
        raise SystemExit("give --schedule (group, sched, pair) or --hset (group, tmr, pair)")
    if (a.mode == "pair") != bool(a.rows):
        raise SystemExit("--rows goes with --mode pair")
    tmr = bool(a.hset) and a.mode in ("tmr", "pair")
    redundant = bool(a.schedule) and a.mode in ("sched", "pair")
    fp.set_acc_bits(a.acc_bits)

    bc = load_chain_module(Path(__file__).with_name(a.chain))
    pkg = bc.load_package(a.pkg)
    chain = Chain(bc, pkg)
    chunks = df_meta(pkg, a.pe, a.df)["chunk"]
    space = fault_space(pkg, bc, a.df, a.pe, chunks)
    n_img = len(pkg["images"])
    layer_of_slot = np.array([s[0] for s in space], np.int64)
    p_of_slot = np.array([s[1] for s in space], np.int64)

    sched = parse_schedule(a.schedule) if a.schedule else {}
    pes = [r * a.pe + c for r, c in parse_pes(a.hset)] if a.hset else None
    slots = [j for j in range(len(space)) if int(layer_of_slot[j]) in sched] if sched else None
    rng = np.random.default_rng([a.seed, MODE_CODE[a.mode], DF_CODE[a.df]])
    src = []
    if a.mode == "pair":
        first_slot = {}
        for j, (layer, p, _, _) in enumerate(space):
            first_slot.setdefault(layer, j)
        picked = []
        for fi, f in enumerate(a.rows.split(",")):
            rep = json.loads(Path(f).read_text())
            if rep["df"] != a.df or rep.get("acc_bits", 32) != a.acc_bits or rep.get("mode", "uniform") not in ("uniform", "group"):
                raise SystemExit(f"{f}: not an unprotected campaign of {a.df}, {a.acc_bits} bits")
            for r in rep["rows"]:
                inG = r["layer"] in sched if sched else (r["r"] * a.pe + r["c"]) in pes
                if r["fail"] and inG:
                    for cp in (range(3) if tmr else (0,)):
                        picked.append(r)
                        src.append([fi, int(r["i"]), cp])
        d = {"slot": np.array([first_slot[r["layer"]] + r["p"] for r in picked], np.int64),
             **{k: np.array([r[k] for r in picked], np.int64) for k in ("cycle", "r", "c", "reg", "bit", "image")}}
        a.n, space_size = len(picked), 0
        copy = np.array([s[2] for s in src], np.int64)
    else:
        d, space_size = draw(space, a.pe, a.n, rng, np.arange(n_img, dtype=np.int64), slots=slots, pes=pes)
        copy = rng.integers(0, 3, size=a.n) if a.mode == "tmr" else np.zeros(a.n, np.int64)
    if a.mode == "tmr":
        space_size *= 3
    if a.mode == "sched":
        space_size = int(sum((2 if sched[int(layer_of_slot[j])] == 1 else 1) * space[j][3]
                             for j in range(len(space)) if int(layer_of_slot[j]) in sched)) \
            * a.pe * a.pe * sum(widths())
    full_space = int(sum(s[3] for s in space)) * a.pe * a.pe * sum(widths())

    head = {"mode": a.mode, "df": a.df, "pe": a.pe, "pkg": str(a.pkg), "bit": a.bit, "acc_bits": a.acc_bits,
            "schedule": a.schedule, "hset": a.hset, "seed": a.seed, "n_target": a.n, "passes": len(space),
            "image_pool": int(n_img), "space_bitcycles": int(space_size), "full_space_bitcycles": full_space,
            "rows_from": a.rows}

    if a.info:
        print(json.dumps(head))
        return

    order = [int(i) for i in np.argsort(d["image"], kind="stable")]
    done = {}
    spent = 0.0
    if a.resume and a.out.exists():
        old = json.loads(a.out.read_text())
        if {k: old.get(k) for k in head} != head:
            raise SystemExit("checkpoint was written for another campaign")
        done = {r["i"]: r for r in old["rows"]}
        spent = float(old["seconds"])

    if a.backend == "board":
        board = BoardPasses(open_board(a.bit, a.df, a.pe, a.pe, a.acc_bits), a.df, a.pe, tmr)
    else:
        board = TbPasses(a.work, a.df, a.pe, a.acc_bits, pes if tmr else None)
    t0 = time.time()

    def save():
        rows = [done[i] for i in sorted(done)]
        k = sum(r["fail"] for r in rows)
        n = len(rows)
        lo, hi = clopper_pearson(k, n) if n else (0.0, 1.0)
        rep = dict(head, samples=n, failures=k, changed=sum(r["changed"] for r in rows),
                   F=k / n * space_size if n else 0.0, F_cp95=[lo * space_size, hi * space_size],
                   per_register={g: {"samples": sum(r["reg"] == j for r in rows),
                                     "failures": sum(r["fail"] for r in rows if r["reg"] == j)}
                                 for j, g in enumerate(("input", "weight", "partial_sum"))},
                   board_passes=board.passes, seconds=spent + time.time() - t0, rows=rows)
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rep))
        tmp.replace(a.out)
        return rep

    passes_of, state_img, st, apad = {}, None, None, {}
    todo = [i for i in order if i not in done]
    for count, idx in enumerate(todo, 1):
        img = int(d["image"][idx])
        if img != state_img:
            st = chain.forward(pkg["images"][img:img + 1])
            state_img, apad = img, {}
        slot = int(d["slot"][idx])
        layer, p = int(layer_of_slot[slot]), int(p_of_slot[slot])
        if layer not in passes_of:
            passes_of[layer] = LayerPasses(a.df, st["A"][layer].shape, chain.Bi[layer], a.pe, a.pe,
                                           int(chunks[layer]))
        lp = passes_of[layer]
        if layer not in apad:
            apad[layer] = lp.pad_a(st["A"][layer])
        A_sub, B_sub = lp.operands(apad[layer], p)
        ref = A_sub.astype(np.int64) @ B_sub.astype(np.int64)
        up = fp.Upset(pe_r=int(d["r"][idx]), pe_c=int(d["c"][idx]), reg=int(d["reg"][idx]),
                      bit=int(d["bit"][idx]), cycle=int(d["cycle"][idx]))
        mismatch = 0
        if redundant and sched[layer] == 1:
            O1 = board.run(A_sub, B_sub, up)
            O2 = board.run(A_sub, B_sub, None)
            mismatch = int(not np.array_equal(O1, O2))
            O = O1 if not mismatch else board.run(A_sub, B_sub, None)
            D = O - ref
        elif redundant and sched[layer] == 2:
            u = lp.M
            if a.df == "WS" or 2 * u > a.pe:
                raise SystemExit(f"level 2 on layer {layer}: needs IS or OS and at most {a.pe // 2} output positions")
            A2 = A_sub.copy()
            A2[u:2 * u] = A2[:u]
            O = board.run(A2, B_sub, up)
            mismatch = int(not np.array_equal(O[:u], O[u:2 * u]))
            if mismatch:
                O = board.run(A2, B_sub, None)
            D = np.zeros(ref.shape, np.int64)
            D[:u] = O[:u] - ref[:u]
        else:
            O = board.run(A_sub, B_sub, up, int(copy[idx]))
            D = O - ref
        fail = 0
        if D.any():
            logits = chain.resume(st, layer, lp.add_delta(st["S"][layer], p, D))
            fail = int(int(np.argmax(logits[0])) != st["cls"])
        done[idx] = {"i": idx, "layer": layer, "p": p, "r": up.pe_r, "c": up.pe_c, "reg": up.reg, "bit": up.bit,
                     "cycle": up.cycle, "copy": int(copy[idx]), "image": img, "mismatch": mismatch,
                     "changed": int(D.any()), "fail": fail}
        if src:
            done[idx]["src"] = src[idx]
        if count % a.checkpoint == 0:
            save()
    rep = save()
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
