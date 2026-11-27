#!/usr/bin/env python3
"""The judge's image pool of a network: test images, those the float twin classifies correctly (the pool),
and the pool images the INT8 chain classifies correctly.

    python pool_count.py --model-name <m> --model-module <mod> --checkpoint <ckpt> --dataset <dir> \\
        --dataset-name <name> --calib <json> [--avgpool-rail input --avgpool-range R] --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("--model-name", "--model-module", "--checkpoint", "--dataset", "--dataset-name", "--calib", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--avgpool-rail", default="consumer")
    ap.add_argument("--avgpool-range", type=float, default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase2_upset_evaluation"))
    from phase2.dataset import make_image_dataset
    from phase2.float_twin import to_float_twin
    from phase2.model_io import load_model
    from phase2.seuline.rtlsfi import Chain

    torch.set_num_threads(1)
    twin, _ = to_float_twin(load_model(a.model_module, a.checkpoint))
    twin.eval()
    ds = make_image_dataset(a.dataset_name, a.dataset, split="test", device="cpu")
    n_test = len(ds._ds)
    ds.restrict_to_clean_correct(twin)
    idx = np.asarray(ds._indices)
    items = [ds._ds[int(i)] for i in idx]
    X = torch.stack([x for x, _y in items]).float()
    y = np.array([int(t) for _x, t in items])
    ch = Chain(twin, json.loads(Path(a.calib).read_text()), 0, X[:512], a.avgpool_rail, a.avgpool_range)
    pred = np.concatenate([ch.logits(X[s:s + 256]).argmax(1).numpy() for s in range(0, len(X), 256)])
    rep = {"model": a.model_name, "test_images": n_test, "pool_float_twin_correct": int(len(idx)),
           "pool_int8_chain_correct": int((pred == y).sum())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
