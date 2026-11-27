"""Input range of every average pooling of a model, over its calibration images.

    python -m phase2.seuline.poolrail --model-module <mod:Callable> --checkpoint <pt> \\
        --calib <model>.calib.json --dataset-name cifar10 --output <json>

Rails (a) pin a requantizer whose path to its consumers crosses an average
pooling at the pooling's input range (``fault_line.rails``): the consumer's
calibrated range ``A`` is measured after the pooling, which shrinks it. The
range here is the statistic ``A`` of ``phase2.calibrate``, the largest magnitude
over the calibration images, which are drawn again exactly as calibrate draws
them (seed, split and count from the calib file). Every ``A`` is recomputed on
the same images, and the script stops if one differs from the calib file, so
the images are shown to be the calibration set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

REL_TOL = 1e-5


def measure(model: nn.Module, calib: dict, dataset: str, dataset_name: str, batch: int) -> dict:
    from phase2.calibrate import _chunks, _collect_float_stats, _draw_inputs
    from phase2.float_twin import to_float_twin
    from phase2.model_split import enumerate_sa_layers, enumerate_sa_layers_general
    from phase2.seuline.graph import build_program

    twin, _ = to_float_twin(model)
    twin.eval()
    gemm = (enumerate_sa_layers(twin) if isinstance(twin, nn.Sequential)
            else list(enumerate_sa_layers_general(twin)))
    draw = argparse.Namespace(n_calib=int(calib["n_calib"]), dataset=dataset, dataset_name=dataset_name,
                              dataset_split=calib["dataset_split"])
    inputs = _draw_inputs(draw, tuple(calib["input_shape"]), np.random.default_rng(int(calib["provenance"]["seed"])))
    A, _W, _z, _i, _o = _collect_float_stats(twin, gemm, inputs, batch=batch, device="cpu")
    err = {L: abs(A[L] - float(calib["layers"][str(L)]["A"])) / max(float(calib["layers"][str(L)]["A"]), 1e-30)
           for L in A}
    if max(err.values()) > REL_TOL:
        raise SystemExit(f"the drawn images are not the calibration set: A differs by {err}")

    pools = {n: m for n, m in twin.named_modules() if type(m) is nn.AvgPool2d}
    rng = {n: 0.0 for n in pools}
    hooks = [m.register_forward_pre_hook(
        lambda _m, inp, n=n: rng.__setitem__(n, max(rng[n], float(inp[0].detach().abs().max()))))
        for n, m in pools.items()]
    try:
        with torch.no_grad():
            for lo, hi in _chunks(inputs.shape[0], batch):
                twin(inputs[lo:hi])
    finally:
        for h in hooks:
            h.remove()
    through = {}
    for L in range(len(gemm) - 1):
        p = build_program(twin, L).pool_on_path
        if p is not None:
            through[str(L)] = {"pool": p, "consumer_A": [float(calib["layers"][str(c)]["A"])
                                                         for c in build_program(twin, L).consumers]}
    return {"model": calib["model"], "seed": int(calib["provenance"]["seed"]), "n_calib": int(calib["n_calib"]),
            "dataset_split": calib["dataset_split"], "dataset_name": dataset_name,
            "pool_input_range": rng, "layers_through_pool": through,
            "A_max_rel_err": float(max(err.values()))}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="phase2.seuline.poolrail", description=__doc__.split("\n")[0])
    p.add_argument("--model-module", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--calib", required=True)
    p.add_argument("--dataset", default=None, help="dataset root; default the calib file's")
    p.add_argument("--dataset-name", required=True, help="the calib file does not record it")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--output", required=True)
    a = p.parse_args(argv)
    from phase2.calibrate import _load_model

    calib = json.loads(Path(a.calib).read_text())
    rep = measure(_load_model(a.model_module, a.checkpoint), calib, a.dataset or calib["dataset"],
                  a.dataset_name, a.batch)
    rep["calib"] = str(a.calib)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
