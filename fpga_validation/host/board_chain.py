"""The integer network of the exact engine's judge, in numpy only (board package reference).

``chain_numpy(pkg, x_int8, gemm=None)`` runs a network exported by
``tools_local/seuline/board_export.py`` on INT8 network inputs. It imports numpy only, so it
runs on the board's ARM; ``gemm`` lets the caller compute every GEMM sum itself (the PL array).

Every GEMM k reads ``codes = clip(rint(v / sa_k), -128, 127)`` of the value ``v`` that
reaches it (GEMM 0 reads the given INT8 input), forms ``A`` (M x K, im2col: row m = oh * W_out + ow,
K order c_in, kh, kw; one row for a linear layer) and ``B`` (K x N, the INT8 weights), takes the
INT32 sum ``S = A @ B`` (or ``gemm(k, A, B)``), and writes ``(S + b_k) * sa_k * sw_k``; every
GEMM but the last then requantizes, ``clip(rint(. / req_k), -128, 127) * req_k``. ReLU,
pooling, flatten and the skip add act on these dequantized values, as in the chain the judge
runs (``rtlsfi.Chain``, twin_gap's quantizers). ``rint`` rounds half to even, as torch.round.
"""

from __future__ import annotations

import json

import numpy as np


def load_package(path: str) -> dict:
    """The package as a dict; ``golden_acts`` / ``golden_sums`` become per-GEMM lists."""
    z = np.load(path, allow_pickle=False)
    pkg = {k: z[k] for k in z.files}
    pkg["meta"] = json.loads(str(pkg.pop("meta_json")))
    n = pkg["meta"]["n_gemm"]
    for key in ("golden_acts", "golden_sums"):
        if f"{key}_0" in pkg:
            pkg[key] = [pkg.pop(f"{key}_{k}") for k in range(n)]
    return pkg


load = load_package


def im2col(x: np.ndarray, kh: int, kw: int, stride, padding) -> np.ndarray:
    """(B, C, H, W) -> (B, M, K): row m = oh * W_out + ow, column (c, i, j) = c * kh * kw + i * kw + j."""
    B, C, H, W = x.shape
    sh, sw = stride
    ph, pw = padding
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    Ho = (H + 2 * ph - kh) // sh + 1
    Wo = (W + 2 * pw - kw) // sw + 1
    cols = np.stack([xp[:, :, i:i + sh * (Ho - 1) + 1:sh, j:j + sw * (Wo - 1) + 1:sw]
                     for i in range(kh) for j in range(kw)], axis=2)
    return cols.reshape(B, C * kh * kw, Ho * Wo).transpose(0, 2, 1), (Ho, Wo)


def _pool(x: np.ndarray, p: dict, kind: str) -> np.ndarray:
    kh, kw = p["kernel"]
    sh, sw = p["stride"]
    ph, pw = p["padding"]
    if p.get("ceil_mode"):
        raise NotImplementedError("ceil_mode pooling")
    if kind == "maxpool":
        if tuple(p["dilation"]) != (1, 1):
            raise NotImplementedError("dilated max pooling")
        xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=-np.inf)
    else:
        if (ph, pw) != (0, 0) or p.get("divisor_override") is not None:
            raise NotImplementedError("padded or divisor-overridden average pooling")
        xp = x
    B, C, H, W = xp.shape
    Ho = (H - kh) // sh + 1
    Wo = (W - kw) // sw + 1
    win = [xp[:, :, i:i + sh * (Ho - 1) + 1:sh, j:j + sw * (Wo - 1) + 1:sw] for i in range(kh) for j in range(kw)]
    if kind == "maxpool":
        return np.maximum.reduce(win)
    acc = win[0].copy()
    for w_ in win[1:]:
        acc = acc + w_
    return acc / (kh * kw)


def _codes(v: np.ndarray, step: float) -> np.ndarray:
    return np.clip(np.rint(v / step), -128, 127).astype(np.int64)


def chain_numpy(pkg: dict, x_int8: np.ndarray, gemm=None) -> dict:
    """Run a batch of INT8 inputs (B, *input_shape).

    Returns ``logits`` (B, classes), ``acts`` (per GEMM, the INT8 codes it reads: GEMM input
    activations, B x the layer's input shape), ``gemm_inputs`` (per GEMM, ``(A, B)`` with A of shape
    (batch, M, K) INT8 and B (K, N) INT8) and ``sums`` (per GEMM, INT32 S, batch x M x N).
    ``gemm(k, A, B)`` gets one image's A (M x K) and B and returns its INT32 S (M x N).
    """
    meta = pkg["meta"]
    n = meta["n_gemm"]
    sa, sw, req = meta["sa"], meta["sw"], meta["req"]
    x_int8 = np.asarray(x_int8)
    v = [None] * meta["n_slots"]
    v[0] = x_int8.astype(np.float64) * sa[0]
    acts, mats, sums = [None] * n, [None] * n, [None] * n
    for op in meta["ops"]:
        xs = [v[i] for i in op["ins"]]
        p, kind = op["p"], op["kind"]
        if kind in ("conv2d", "linear"):
            k = op["gemm"]
            c = x_int8.astype(np.int64) if k == 0 and op["ins"][0] == 0 else _codes(xs[0], sa[k])
            w = pkg[f"w{k}"].astype(np.int64)
            Bm = w.reshape(w.shape[0], -1).T
            if kind == "conv2d":
                if tuple(p["dilation"]) != (1, 1):
                    raise NotImplementedError("dilated convolution")
                A, (Ho, Wo) = im2col(c, w.shape[2], w.shape[3], p["stride"], p["padding"])
            else:
                A = c.reshape(c.shape[0], 1, -1)
            if gemm is None:
                S = np.einsum("bmk,kn->bmn", A, Bm, optimize=True)
            else:
                S = np.stack([np.asarray(gemm(k, A[i].astype(np.int8), Bm.astype(np.int8)), np.int64)
                              for i in range(A.shape[0])])
            S = ((S + (1 << 31)) % (1 << 32)) - (1 << 31)
            acts[k], mats[k], sums[k] = c.astype(np.int8), (A.astype(np.int8), Bm.astype(np.int8)), S.astype(np.int32)
            b = pkg.get(f"b{k}")
            tot = S + (0 if b is None else b.astype(np.int64)[None, None, :])
            y = tot.astype(np.float64) * (sa[k] * sw[k])
            # back to the module's output layout: (B, N, Ho, Wo) for a convolution, (B, N) for a linear layer
            y = y.transpose(0, 2, 1).reshape(y.shape[0], -1, Ho, Wo) if kind == "conv2d" else y[:, 0, :]
            if k != n - 1:
                y = _codes(y, req[k]).astype(np.float64) * req[k]
        elif kind == "relu":
            y = np.maximum(xs[0], 0.0)
        elif kind in ("maxpool", "avgpool"):
            y = _pool(xs[0], p, kind)
        elif kind == "flatten":
            if (p["start_dim"], p["end_dim"]) != (1, -1):
                raise NotImplementedError("flatten other than (1, -1)")
            y = xs[0].reshape(xs[0].shape[0], -1)
        elif kind == "add":
            y = xs[0] + xs[1]
        elif kind == "identity":
            y = xs[0]
        else:
            raise ValueError(f"unknown operation {kind!r}")
        v[op["out"]] = y
    return {"logits": v[meta["out_slot"]], "acts": acts, "gemm_inputs": mats, "sums": sums}
