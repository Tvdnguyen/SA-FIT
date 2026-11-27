"""Quantized data of one layer, and the exact change an operand upset makes.

An operand upset moves every cell it reaches by ``co(cell) * (v' - v)`` times
the dequantization scale of the layer, with ``v`` the struck INT8 value, ``v'``
its value after the flip, and one co-operand ``co(cell)`` per cell, found from
the reduction index ``k`` of the library row (``phase1.algorithm2.k_index``).
``layer_data_for`` returns the clean pre-activation and the quantized operands
of a layer on the test inputs; ``check_delta`` recomputes the change of every
cell through an explicit im2col and the exact INT8 product table, the reference
of the tests.
"""

from __future__ import annotations

import numpy as np

INT8_MAX = 127


def exact_mul_table() -> np.ndarray:
    """``T[a, b] = int8(a) * int8(b)`` for two's-complement bytes ``a, b``."""
    s = np.arange(256, dtype=np.int64)
    s = np.where(s < 128, s, s - 256)
    return np.outer(s, s)


# --------------------------------------------------------------------------- #
# Layer data (the twin side)                                                  #
# --------------------------------------------------------------------------- #
def load_twin_test(args, dev):
    """The float twin on ``dev`` and the clean-correct test images and labels."""
    import torch

    from phase2.dataset import make_image_dataset
    from phase2.float_twin import to_float_twin
    from phase2.model_io import load_model

    raw = load_model(args.model_module, args.checkpoint)
    twin, _ = to_float_twin(raw)
    twin.eval()
    ds = make_image_dataset(args.dataset_name, args.dataset, split="test", device="cpu")
    clean = ds.restrict_to_clean_correct(twin)
    imgs, labels = [], []
    for i in ds._indices:
        im, lab = ds._ds[int(i)]
        imgs.append(im)
        labels.append(int(lab))
    if dev.type == "cuda":
        # TF32 rounds the products to a 10-bit mantissa on Ampere GPUs, enough to
        # flip a clean-correct image of the CPU twin.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    twin.to(dev)
    X = torch.stack(imgs).float().to(dev)
    return twin, X, np.asarray(labels, np.int64), clean


def layer_data_for(twin, X, y: np.ndarray, calib: dict, L: int, dev):
    """``LayerData`` of SA layer ``L`` on the images ``X``, F2 checked on every label."""
    import torch
    from torch import nn

    from phase2.layer_data import LayerData, split_layer

    n_img = len(y)
    F1, f2raw, target, _, needs_x = split_layer(twin, L)
    cap = {}
    hook = target.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("x", inp[0].detach()))
    Zs, Xs = [], []
    with torch.no_grad():
        for i in range(0, n_img, 512):
            z = F1(X[i:i + 512])
            Zs.append(z.reshape(z.shape[0], -1).cpu().numpy().astype(np.float32))
            Xs.append(cap["x"].cpu().numpy())
    hook.remove()
    Lc = calib["layers"][str(L)]
    shape = tuple(Lc["out_pre_shape"])
    Z = np.concatenate(Zs)
    if Z.shape[1] != int(np.prod(shape)):
        raise AssertionError(f"layer {L}: F1 output {Z.shape[1]} != calib {shape}")
    xin = np.concatenate(Xs)
    xq = np.clip(np.rint(xin / (Lc["A"] / INT8_MAX)), -INT8_MAX, INT8_MAX).astype(np.int16)
    wt = target.weight.detach().cpu().numpy()
    wq = np.clip(np.rint(wt / (Lc["W"] / INT8_MAX)), -INT8_MAX, INT8_MAX)
    wq = wq.astype(np.int16).reshape(wt.shape[0], -1)
    if isinstance(target, nn.Conv2d):
        if target.groups != 1 or isinstance(target.padding, str):
            raise ValueError(f"layer {L}: grouped or string-padded conv unsupported")
        kh, kw = target.kernel_size
        geom = (target.in_channels, kh, kw, *target.stride, *target.padding, *target.dilation)
    else:
        xq = xq.reshape(xq.shape[0], -1)
        geom = None
    if needs_x:
        f2 = lambda zt, img, _f=f2raw: _f(zt, X[torch.as_tensor(np.asarray(img), device=dev)])
    else:
        f2 = lambda zt, img, _f=f2raw: _f(zt, None)
    z_sat = float(Lc["z_sat"]) if Lc.get("has_downstream_requant", True) else None
    with torch.no_grad():
        agree = []
        for i in range(0, n_img, 512):
            j = np.arange(i, min(i + 512, n_img))
            got = f2(torch.from_numpy(Z[j]).to(dev).view((len(j),) + shape), j)
            agree.append(got.argmax(1).cpu().numpy() == y[j])
    agree = np.concatenate(agree)
    if not agree.all():
        raise AssertionError(f"layer {L}: F2 on clean z misclassifies {int((~agree).sum())} "
                             "clean-correct images")
    ld = LayerData(Z=Z, shape=shape, f2=f2, AW=float(Lc["A"]) * float(Lc["W"]),
                   z_sat=z_sat, wq=wq, xq=xq, geom=geom)
    bias = (target.bias.detach().cpu().numpy().astype(np.float64).tolist()
            if getattr(target, "bias", None) is not None else None)
    return ld, {"n_img": n_img, "z_sat": z_sat, "substitution_split": bool(needs_x),
                "shape": list(shape), "bias": bias}


# --------------------------------------------------------------------------- #
# Independent check of the perturbation                                       #
# --------------------------------------------------------------------------- #
def check_delta(ld, reg: str, bit: int, cells_of_row: dict, k_of_row: dict,
                img_of_row: dict, delta_of_row: dict, mul: np.ndarray) -> dict:
    """Recompute each cell's delta through an explicit im2col (torch unfold).

    ``layer_data.cooperands`` reads the receptive field by index arithmetic; this
    path reads it from ``unfold``, whose row order (C_in, kh, kw) is PyTorch's
    own weight flattening. Equal deltas on every cell prove the k convention,
    the struck operand, the co-operand and the flip direction together.
    """
    import torch
    import torch.nn.functional as F

    worst = 0.0
    n_cells = 0
    shared_ok = True
    if ld.geom is None:
        # A Linear layer has no im2col: the input row is the flat layer input,
        # the weight row the output feature, so the check reads both directly.
        for row, cells in cells_of_row.items():
            k = int(k_of_row[row])
            img = int(img_of_row[row])
            if reg == "input":
                v = np.full(len(cells), int(ld.xq[img, k]), np.int64)
                co = ld.wq[cells, k].astype(np.int64)
            else:
                shared_ok &= bool(np.all(cells == cells[0]))
                v = ld.wq[cells, k].astype(np.int64)
                co = np.full(len(cells), int(ld.xq[img, k]), np.int64)
            d = (mul[(v & 0xFF) ^ (1 << bit), co & 0xFF]
                 - mul[v & 0xFF, co & 0xFF]).astype(np.float64) * ld.AW / INT8_MAX ** 2
            worst = max(worst, float(np.max(np.abs(d - delta_of_row[row]))))
            n_cells += len(cells)
        tol = 1e-9 * max(1.0, ld.AW)
        return {"rows": len(cells_of_row), "cells": n_cells, "max_abs_diff": worst,
                "one_struck_operand": shared_ok, "pass": worst <= tol and shared_ok}

    C, H, W = ld.shape
    _C_in, kh, kw, sh, sw, ph, pw, dh, dw = ld.geom
    for row, cells in cells_of_row.items():
        k = int(k_of_row[row])
        img = int(img_of_row[row])
        U = F.unfold(torch.from_numpy(ld.xq[img:img + 1].astype(np.float64)),
                     kernel_size=(kh, kw), dilation=(dh, dw), padding=(ph, pw),
                     stride=(sh, sw))[0].numpy().astype(np.int64)
        c = cells // (H * W)
        m = cells % (H * W)
        if reg == "input":
            shared_ok &= bool(np.all(m == m[0]))
            v = U[k, m]
            co = ld.wq[c, k].astype(np.int64)
        else:
            shared_ok &= bool(np.all(c == c[0]))
            v = ld.wq[c, k].astype(np.int64)
            co = U[k, m]
        pa = v & 0xFF
        pb = co & 0xFF
        d = (mul[pa ^ (1 << bit), pb] - mul[pa, pb]).astype(np.float64) * ld.AW / INT8_MAX ** 2
        worst = max(worst, float(np.max(np.abs(d - delta_of_row[row]))))
        n_cells += len(cells)
    tol = 1e-9 * max(1.0, ld.AW)
    return {"rows": len(cells_of_row), "cells": n_cells, "max_abs_diff": worst,
            "one_struck_operand": shared_ok, "pass": worst <= tol and shared_ok}
