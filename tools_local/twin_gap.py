"""Gap between the float twin and the integer network it stands for.

    python tools_local/twin_gap.py --model-name lenet5 \\
        --model-module phase2.models.lenet5_float:LeNet5Float --checkpoint ckpts/LeNet5Float_mnist.pt \\
        --dataset data --dataset-name mnist --calib runs/calib/lenet5.calib.json \\
        --images 1000 --out <json>

Needs PYTHONPATH on a tree that has phase2.seuline (the requantizer consumers come
from seuline.graph). On the first clean-correct test images, for every GEMM layer:

  one layer  the layer's input from the twin, rounded to INT8 at the calibrated operand
             step A/127 and clamped to [-128, 127], times the weights rounded to INT8 at
             W/127, summed exactly, plus the bias rounded to the product step: the INT32
             sum the array computes on that layer's operands.
  chained    the integer network end to end. Every GEMM input is rounded to its operand
             step, and every GEMM sum but the last is requantized as in rails (a): rounded
             to the operand step of the GEMMs that read it (behind a skip-add, those that
             read the sum) and clamped to INT8, before ReLU, pooling or the add. The add
             itself and average pooling run on the dequantized values; the next GEMM input
             rounds their result.

With --avgpool-rail input, a requantizer whose path to its consumers crosses an average
pooling writes at the step of the pooling's input instead, its largest magnitude on the
evaluated images over 127: the consumer's calibrated range is measured after the
pooling, which shrinks it.

Each is compared with the twin's pre-activation output z of the layer. The JSON gives,
per layer, the largest, 99.9th-percentile and mean absolute difference over all cells and
images, each divided by the range of z over the same images (max - min), and the argmax
agreement of the chained network with the twin.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from phase2.dataset import make_image_dataset
from phase2.float_twin import to_float_twin
from phase2.model_io import load_model
from phase2.model_split import enumerate_sa_layers_general
from phase2.seuline.graph import build_program

QMAX = 127
KEEP = 2_000_000  # per-layer subsample of absolute differences kept for the percentile


def q(x: torch.Tensor, step: float) -> torch.Tensor:
    return torch.clamp(torch.round(x / step), -QMAX - 1, QMAX)


def avgpool_on_path(model: nn.Module, target: str) -> str | None:
    """The average pooling module between GEMM ``target`` and the GEMMs that read it, if any."""
    import torch.fx as fx

    gm = fx.symbolic_trace(copy.deepcopy(model))
    mods = dict(gm.named_modules())
    gem = {n for n, m in mods.items() if isinstance(m, (nn.Conv2d, nn.Linear))}
    start = [n for n in gm.graph.nodes if n.op == "call_module" and n.target == target]
    stack, seen, hit = list(start[0].users), set(), None
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.op == "call_module" and n.target in gem:
            continue
        if n.op == "call_module" and isinstance(mods[n.target], nn.AvgPool2d):
            hit = n.target
        stack.extend(n.users)
    return hit


def gemm(m: nn.Module, x: torch.Tensor, w: torch.Tensor, b) -> torch.Tensor:
    if isinstance(m, nn.Conv2d):
        return F.conv2d(x, w, b, m.stride, m.padding, m.dilation, m.groups)
    return F.linear(x, w, b)


class Stat:
    def __init__(self, rng):
        self.mx, self.sum, self.n, self.keep, self.rng = 0.0, 0.0, 0, [], rng

    def add(self, d: torch.Tensor):
        d = d.reshape(-1).double()
        self.mx = max(self.mx, float(d.max()))
        self.sum += float(d.sum())
        self.n += d.numel()
        k = min(d.numel(), KEEP // 10)
        idx = self.rng.choice(d.numel(), size=k, replace=False)
        self.keep.append(d[torch.from_numpy(idx)].numpy())

    def out(self, span: float) -> dict:
        keep = np.concatenate(self.keep)
        return {"max": self.mx / span, "p999": float(np.quantile(keep, 0.999)) / span,
                "mean": self.sum / self.n / span}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("--model-name", "--model-module", "--checkpoint", "--dataset", "--dataset-name",
              "--calib", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--images", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--avgpool-rail", choices=["consumer", "input"], default="consumer")
    ap.add_argument("--avgpool-range", type=float, default=None,
                    help="with --avgpool-rail input: the pooling-input range to use (the value the "
                         "engine calibrated) instead of the largest magnitude on the evaluated images")
    args = ap.parse_args(argv)
    if args.avgpool_range is not None and args.avgpool_rail != "input":
        ap.error("--avgpool-range needs --avgpool-rail input")

    raw = load_model(args.model_module, args.checkpoint)
    twin32, _ = to_float_twin(raw)
    twin32.eval()
    ds = make_image_dataset(args.dataset_name, args.dataset, split="test", device="cpu")
    acc = ds.restrict_to_clean_correct(twin32)
    idx = ds._indices[: args.images]
    X = torch.stack([ds._ds[int(i)][0] for i in idx]).double()

    twin = copy.deepcopy(twin32).double().eval()
    layers = enumerate_sa_layers_general(twin)
    n = len(layers)
    cal = json.loads(Path(args.calib).read_text())["layers"]
    sa = [float(cal[str(L)]["A"]) / QMAX for L in range(n)]
    sw = [float(cal[str(L)]["W"]) / QMAX for L in range(n)]
    qw = [q(m.weight.detach(), sw[L]) for L, (_nm, m) in enumerate(layers)]
    qb = [None if m.bias is None else torch.round(m.bias.detach() / (sa[L] * sw[L]))
          for L, (_nm, m) in enumerate(layers)]
    # Operand step of the requantizer after each GEMM but the last.
    req = {}
    for L in range(n - 1):
        cons = build_program(twin32, L).consumers
        steps = sorted({sa[c] for c in cons})
        if len(steps) != 1:
            raise SystemExit(f"layer {L}: consumers {cons} carry steps {steps}, not one")
        req[L] = steps[0]
    pooled = {}
    if args.avgpool_rail == "input":
        mods = dict(twin.named_modules())
        for L in range(n - 1):
            p = avgpool_on_path(twin, layers[L][0])
            if p is None:
                continue
            if args.avgpool_range is not None:
                req[L] = args.avgpool_range / QMAX
            else:
                seen = []
                h = mods[p].register_forward_pre_hook(lambda _m, inp: seen.append(inp[0].abs().max()))
                with torch.no_grad():
                    for s in range(0, len(X), args.batch):
                        twin(X[s: s + args.batch])
                h.remove()
                req[L] = float(max(seen)) / QMAX
            pooled[L] = p

    chain = copy.deepcopy(twin)
    cl = enumerate_sa_layers_general(chain)
    with torch.no_grad():
        for L, (_nm, m) in enumerate(cl):
            m.weight.copy_(qw[L] * sw[L])
            if m.bias is not None:
                m.bias.copy_(qb[L] * sa[L] * sw[L])

    cap_in, cap_z, cap_c = {}, {}, {}
    hooks = []
    for L, (_nm, m) in enumerate(layers):
        hooks.append(m.register_forward_pre_hook(
            lambda _m, inp, L=L: cap_in.__setitem__(L, inp[0].detach())))
        hooks.append(m.register_forward_hook(
            lambda _m, _i, out, L=L: cap_z.__setitem__(L, out.detach())))
    for L, (_nm, m) in enumerate(cl):
        hooks.append(m.register_forward_pre_hook(
            lambda _m, inp, L=L: (q(inp[0], sa[L]) * sa[L],)))

        def post(_m, _i, out, L=L):
            cap_c[L] = out.detach()
            return out if L == n - 1 else q(out, req[L]) * req[L]
        hooks.append(m.register_forward_hook(post))

    rng = np.random.default_rng(20261017)
    one = [Stat(rng) for _ in range(n)]
    chn = [Stat(rng) for _ in range(n)]
    zlo = [float("inf")] * n
    zhi = [float("-inf")] * n
    agree = 0
    with torch.no_grad():
        for s in range(0, len(X), args.batch):
            xb = X[s: s + args.batch]
            yt = twin(xb)
            yc = chain(xb)
            agree += int((yt.argmax(1) == yc.argmax(1)).sum())
            for L, (_nm, m) in enumerate(layers):
                z = cap_z[L]
                zlo[L] = min(zlo[L], float(z.min()))
                zhi[L] = max(zhi[L], float(z.max()))
                P = gemm(m, q(cap_in[L], sa[L]), qw[L], qb[L])
                one[L].add((P * sa[L] * sw[L] - z).abs())
                chn[L].add((cap_c[L] - z).abs())
    for h in hooks:
        h.remove()

    res = {"model": args.model_name, "images": int(len(X)), "clean_correct": acc,
           "avgpool_rail": args.avgpool_rail, "avgpool_layers": {str(k): v for k, v in pooled.items()},
           "avgpool_range": {str(k): req[k] * QMAX for k in pooled},
           "argmax_agreement_chained": agree / len(X), "layers": []}
    for L, (nm, _m) in enumerate(layers):
        span = zhi[L] - zlo[L]
        res["layers"].append({"layer": L, "name": nm, "z_range": span,
                              "requant_step": req.get(L), "one_layer": one[L].out(span),
                              "chained": chn[L].out(span)})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"model": res["model"], "agree": res["argmax_agreement_chained"],
                      "one_max": max(r["one_layer"]["max"] for r in res["layers"]),
                      "chain_max": max(r["chained"]["max"] for r in res["layers"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
