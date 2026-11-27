"""Hardware-agnostic software fault injection in the style of PyTorchFI's random neuron injection, on the INT8
networks of the paper, for comparison with the framework.

One injection: an input drawn uniformly from the package pool (test inputs the INT8 network classifies
correctly), a layer drawn uniformly among the conv/FC layers, one element of that layer's raw INT32 output
(GEMM sum, before bias and requantization) drawn uniformly, and one of its 32 bits drawn uniformly; the bit is
flipped, the rest of the network runs on the same INT8 chain as the board and the RTL Monte Carlo
(fv_mc.Chain), and the injection fails if the predicted class changes.

  run: python swfi.py run --pkg board_<net>.npz --net <net> --n 5000 --seed S --out task.json
  agg: python swfi.py agg --runs <dir with task jsons> --accw <accwidth root> --out summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path("/speed-scratch/n_trinh2/mc_campaign/code_v3/fpga_validation")
SEL = {"lenet5": "WS", "cifar_colt": "IS", "traffic_sign_net": "IS", "kws_cnn": "WS", "resnet8": "IS",
       "alexnet": "WS", "vgg16": "IS"}


def flip32(v: int, bit: int) -> int:
    u = (int(v) + (1 << 31)) % (1 << 32) - (1 << 31)
    u = (u & 0xFFFFFFFF) ^ (1 << bit)
    return u - (1 << 32) if u >= (1 << 31) else u


def run(a):
    sys.path.insert(0, str(CODE / "host"))
    sys.path.insert(0, str(CODE / "mc"))
    import fv_mc
    bc = fv_mc.load_chain_module(CODE / "host" / "board_chain.py")
    pkg = bc.load_package(str(a.pkg))
    chain = fv_mc.Chain(bc, pkg)
    n_img, n_gemm = len(pkg["images"]), chain.n
    rng = np.random.default_rng(a.seed)
    img = rng.integers(0, n_img, a.n)
    lay = rng.integers(0, n_gemm, a.n)
    bit = rng.integers(0, 32, a.n)
    u = rng.random(a.n)
    tries = np.zeros(n_gemm, np.int64)
    fails = np.zeros(n_gemm, np.int64)
    bit_tries = np.zeros((n_gemm, 32), np.int64)
    bit_fails = np.zeros((n_gemm, 32), np.int64)
    shape = {}
    t0 = time.time()
    for i0 in np.unique(img):
        sel = np.nonzero(img == i0)[0]
        st = chain.forward(pkg["images"][i0:i0 + 1])
        for j in sel:
            k, b = int(lay[j]), int(bit[j])
            S = st["S"][k]
            shape[k] = S.shape
            e = min(int(u[j] * S.size), S.size - 1)
            m, n = divmod(e, S.shape[1])
            S_new = S.copy()
            S_new[m, n] = flip32(S[m, n], b)
            f = int(np.argmax(chain.resume(st, k, S_new)[0])) != st["cls"]
            tries[k] += 1
            fails[k] += f
            bit_tries[k, b] += 1
            bit_fails[k, b] += f
    out = {"net": a.net, "pkg": str(a.pkg), "seed": a.seed, "n": a.n, "n_img": n_img, "n_gemm": n_gemm,
           "tries": tries.tolist(), "fails": fails.tolist(), "bit_tries": bit_tries.tolist(),
           "bit_fails": bit_fails.tolist(), "elements": {str(k): int(np.prod(s)) for k, s in shape.items()},
           "seconds": time.time() - t0}
    Path(a.out).write_text(json.dumps(out))
    print(a.net, "pvf", fails.sum() / tries.sum(), "s", round(out["seconds"], 1))


def framework_layers(accw: Path, net: str):
    """FIT of every layer at 10/s, 1e-6, selected dataflow, accumulator of W bits (figs_rate.layer_vals)."""
    df = SEL[net]
    for f in sorted(accw.glob(f"acefit_w_{net}/acefit_*_PE8.json")):
        j = json.loads(f.read_text())
        if j["map"] == f"{net}_{df}":
            s = j["fit_bit"] * j["n_run"] * 10.0 / 1e8 * 1e6
            return df, j["n_run"], [L["fit_rel"] * s for L in j["layers"]]
    raise FileNotFoundError(net)


def agg(a):
    runs = {}
    for f in sorted(Path(a.runs).glob("*.json")):
        d = json.loads(f.read_text())
        r = runs.setdefault(d["net"], {"tries": 0, "fails": 0, "seconds": 0.0, "layer_t": None, "layer_f": None,
                                       "elements": {}})
        t, fl = np.array(d["tries"]), np.array(d["fails"])
        r["layer_t"] = t if r["layer_t"] is None else r["layer_t"] + t
        r["layer_f"] = fl if r["layer_f"] is None else r["layer_f"] + fl
        r["tries"] += int(t.sum())
        r["fails"] += int(fl.sum())
        r["seconds"] += d["seconds"]
        r["elements"].update(d["elements"])
    out = {}
    for net, r in runs.items():
        df, n_run, fw = framework_layers(Path(a.accw), net)
        fw = np.array(fw)
        pvf_l = r["layer_f"] / np.maximum(r["layer_t"], 1)
        p = r["fails"] / r["tries"]
        out[net] = {"df": df, "n_run": n_run, "injections": r["tries"], "failures": r["fails"],
                    "pvf": p, "pvf_ci95": 1.96 * np.sqrt(p * (1 - p) / r["tries"]),
                    "cpu_s": r["seconds"],
                    "layer_pvf": pvf_l.tolist(), "layer_tries": r["layer_t"].tolist(),
                    "fw_layer_fit_e-6": fw.tolist(), "fw_total_e-6": float(fw.sum()),
                    "fw_critical_layer": int(np.argmax(fw)), "fw_critical_share": float(fw.max() / fw.sum()),
                    "sw_critical_layer": int(np.argmax(pvf_l)),
                    "fw_share_of_sw_critical": float(fw[int(np.argmax(pvf_l))] / fw.sum())}
        print(net, json.dumps({k: v for k, v in out[net].items() if not isinstance(v, list)}))
    Path(a.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pkg", required=True, type=Path)
    r.add_argument("--net", required=True)
    r.add_argument("--n", type=int, default=5000)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--out", required=True)
    g = sub.add_parser("agg")
    g.add_argument("--runs", required=True)
    g.add_argument("--accw", required=True)
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else agg(a)


if __name__ == "__main__":
    main()
