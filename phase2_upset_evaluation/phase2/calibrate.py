"""INT8 calibration of a network, computed once and read by every later step.

This module calibrates the float twin against the INT8/INT32 arithmetic of the
array and freezes the result to ``runs/calib/<model>_<sha8>.calib.json``. Stage 2
and the board export load that one file, so no calibration happens while upsets
are evaluated.

What is calibrated, per Conv2d/Linear layer L (ordinal ``layer_idx``):

  * ``A`` = max|input activation to L| over the calibration set (a forward-PRE-
    hook quantity — the operand an upset co-multiplies). Sets ``s_a = A/127``.
  * ``W`` = max|weight of L|. Sets ``s_w = W/127``.
  * ``shift`` = the downstream Requantize right-shift, chosen as the **smallest**
    ``s`` whose saturation fraction on L's pre-activation is ``<= sat_target``
    (default 0.1%): a smaller shift saturates more of the tail; a larger one
    wastes dynamic range. Only defined for non-final layers (the final GEMM feeds
    argmax on the raw INT32 psum — no requant, no rail).
  * ``z_sat`` = ``2^shift * A * W / 127`` — the pre-activation value that pins the
    downstream INT8 at the +/-127 rail. By construction ``z_sat`` equals the
    ``rail(shift)`` used to pick the shift.
  * ``has_downstream_requant`` = ``layer_idx < n_gemm - 1`` (structural, model-
    agnostic).

Fidelity block (validation, not a load-bearing input): a self-contained INT
forward (own ``_requantize_int`` = arithmetic right-shift floor + clamp, no
Stage-1 import) is run over the calibration set and compared to the float twin:
argmax agreement and per-layer SQNR.

Pure-math helpers (``_requantize_int``, ``select_shift``) carry the gate-testable
invariants; the calibrate/CLI shell wires them to a model + calibration inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from phase2.float_twin import to_float_twin
from phase2.model_split import enumerate_sa_layers, enumerate_sa_layers_general

_INT8_MIN = -128
_INT8_MAX = 127            # symmetric per-tensor max-abs PTQ denominator
_MAX_SHIFT = 31            # INT32 accumulator width bound on the requant shift
_DEFAULT_N_CALIB = 512
_DEFAULT_SAT_TARGET = 1e-3  # "saturation <= 0.1%" (user-locked shift criterion)
_Z_SAMPLE_CAP = 4_000_000  # per-layer abs pre-activation samples kept for the shift search
_SCHEMA = "phase2-calib-v1"

# INT-forward-supported non-GEMM ops (preserve integer-valued activations).
# AvgPool2d / BatchNorm2d break integer-ness (need folding) — fidelity fails loud
# on them; the A/W/shift/z_sat calibration itself is agnostic to this.
_INT_FWD_PASSTHROUGH = (nn.ReLU, nn.MaxPool2d, nn.Flatten, nn.Identity)


# --------------------------------------------------------------------------- #
# Pure INT-semantics helpers (gate-testable, no model / no I/O)               #
# --------------------------------------------------------------------------- #
def _requantize_int(P: Tensor, shift: int, int8_max: int = _INT8_MAX) -> Tensor:
    """Arithmetic right-shift by ``shift`` then clamp to signed INT8.

    Reproduces Phase-1's ``quantize_to_int8`` semantics WITHOUT importing it
    (constraint #4): ``>>`` on signed integers rounds toward -inf, matched here
    by ``floor(P / 2^shift)``. ``P`` is an integer-valued float tensor (the INT32
    psum); float64 keeps the division exact for |P| < 2^52. Returns an
    integer-valued tensor clamped to ``[-128, int8_max]`` (INT8 range).
    """
    if shift < 0:
        raise ValueError(f"_requantize_int: shift must be >= 0, got {shift}")
    q = P
    if shift > 0:
        q = torch.floor(P / float(1 << shift))
    return torch.clamp(q, _INT8_MIN, int8_max)


def _quantize_operand(x: Tensor, scale: float, int8_max: int = _INT8_MAX) -> Tensor:
    """Round-to-nearest then clamp to the SYMMETRIC INT8 range ``[-int8_max, int8_max]``.

    The clamp is ``[-127, 127]`` (NOT ``[-128, 127]``): symmetric max-abs PTQ
    never emits -128, which is exactly the soundness guarantee the ``/127``
    eps-tier anchor depends on (a -128 co-operand would escape the tier box).
    """
    if scale <= 0:
        raise ValueError(f"_quantize_operand: scale must be > 0, got {scale}")
    return torch.clamp(torch.round(x / scale), -int8_max, int8_max)


def select_shift(
    abs_z: np.ndarray,
    A: float,
    W: float,
    *,
    sat_target: float = _DEFAULT_SAT_TARGET,
    int8_max: int = _INT8_MAX,
    max_shift: int = _MAX_SHIFT,
) -> tuple[int, float, float]:
    """Pick the smallest requant shift whose saturation fraction is ``<= sat_target``.

    ``rail(s) = 2^s * A * W / int8_max`` is the pre-activation value that pins the
    downstream INT8 at the rail. The saturation fraction is the mass of
    ``abs_z`` at or above that rail; it is non-increasing in ``s`` (a larger rail
    excludes fewer cells), so the first satisfying ``s`` is the minimum. Returns
    ``(shift, sat_frac, z_sat)`` with ``z_sat == rail(shift)``, the value stored
    as ``z_sat``.

    Fails loud on a dead layer (``A*W <= 0``) or if even ``max_shift`` cannot
    bring saturation under the target (a pathological heavy tail).
    """
    AW = float(A) * float(W)
    if AW <= 0.0:
        raise ValueError(
            f"select_shift: A*W={AW} <= 0 (dead layer: A={A}, W={W}); "
            "calibration is undefined — check the checkpoint / calib inputs."
        )
    if abs_z.size == 0:
        raise ValueError("select_shift: empty pre-activation sample")
    base = AW / int8_max
    sat_frac = 1.0
    for s in range(0, max_shift + 1):
        rail = (2.0 ** s) * base
        sat_frac = float(np.mean(abs_z >= rail))
        if sat_frac <= sat_target:
            return s, sat_frac, rail
    raise ValueError(
        f"select_shift: shift={max_shift} still saturates {sat_frac:.4%} "
        f"(> target {sat_target:.4%}); pre-activation tail is pathological."
    )


# --------------------------------------------------------------------------- #
# Self-contained INT forward (fidelity only)                                  #
# --------------------------------------------------------------------------- #
def _int_forward(
    children: list[nn.Module],
    ord_by_id: dict[int, int],
    x: Tensor,
    A: dict[int, float],
    W: dict[int, float],
    shifts: dict[int, int],
    *,
    int8_max: int = _INT8_MAX,
) -> tuple[Tensor, dict[int, Tensor]]:
    """Chained INT8/INT32 forward of the float twin (float64 for exact GEMM).

    Mirrors the hardware pipeline: quantize the L0 input to ``s_a = A/127``, run
    each GEMM in the integer domain (quantized weights + bias in psum units),
    carry ReLU/MaxPool/Flatten on the integer psum, and requantize
    (``floor(P/2^shift)`` + clamp) at each layer boundary before the next GEMM.
    The final GEMM has no requant — its raw psum is the logits (argmax invariant
    to the positive output scale).

    Returns ``(int_logits, {layer_idx: dequantized pre-activation})`` where the
    dequant ``P * (s_in * s_w)`` is the INT estimate of the float twin's ``z_out``
    (paired for SQNR).
    """
    n_gemm = len(A)
    cur = _quantize_operand(x, A[0] / int8_max, int8_max).to(torch.float64)
    cur_scale = A[0] / int8_max
    int_zout: dict[int, Tensor] = {}

    for m in children:
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            L = ord_by_id[id(m)]
            if L > 0:
                cur = _requantize_int(cur, shifts[L - 1], int8_max)
                cur_scale = cur_scale * (2.0 ** shifts[L - 1])
            s_w = W[L] / int8_max
            q_w = _quantize_operand(m.weight.detach().double(), s_w, int8_max)
            q_b = None
            if m.bias is not None:
                q_b = torch.round(m.bias.detach().double() / (cur_scale * s_w))
            if isinstance(m, nn.Conv2d):
                P = F.conv2d(cur, q_w, q_b, m.stride, m.padding, m.dilation, m.groups)
            else:
                P = F.linear(cur, q_w, q_b)
            psum_scale = cur_scale * s_w
            int_zout[L] = P * psum_scale
            cur = P
            cur_scale = psum_scale
        elif isinstance(m, nn.ReLU):
            cur = torch.relu(cur)
        elif isinstance(m, nn.MaxPool2d):
            cur = F.max_pool2d(cur, m.kernel_size, m.stride, m.padding)
        elif isinstance(m, nn.Flatten):
            cur = torch.flatten(cur, start_dim=m.start_dim, end_dim=m.end_dim)
        elif isinstance(m, nn.Identity):
            pass
        else:
            raise ValueError(
                f"_int_forward: unsupported op {type(m).__name__} for INT "
                "fidelity (only Conv2d/Linear/ReLU/MaxPool2d/Flatten/Identity "
                "preserve integer activations). Fold BatchNorm/AvgPool first or "
                "run with --no-fidelity."
            )
    return cur, int_zout


# --------------------------------------------------------------------------- #
# Calibration passes                                                          #
# --------------------------------------------------------------------------- #
def _chunks(n: int, batch: int):
    for start in range(0, n, batch):
        yield start, min(start + batch, n)


def _collect_float_stats(
    twin: nn.Sequential,
    gemm: list[tuple[int, nn.Module]],
    inputs: Tensor,
    *,
    batch: int,
    device: str,
) -> tuple[dict[int, float], dict[int, float], dict[int, list[np.ndarray]],
           dict[int, tuple[int, ...]], dict[int, tuple[int, ...]]]:
    """Forward the calibration set through the float twin under pre/forward hooks.

    Returns ``(A, W, z_abs, in_shape, out_shape)``: ``A`` = running max|input|
    (pre-hook), ``W`` = max|weight| (static), ``z_abs`` = per-layer abs
    pre-activation samples (for the shift search), and the layer input / pre-
    activation shapes (provenance).
    """
    ord_by_id = {id(m): i for i, (_pos, m) in enumerate(gemm)}
    A: dict[int, float] = {i: 0.0 for i in range(len(gemm))}
    W: dict[int, float] = {
        i: float(m.weight.detach().abs().max().item())
        for i, (_pos, m) in enumerate(gemm)
    }
    z_abs: dict[int, list[np.ndarray]] = {i: [] for i in range(len(gemm))}
    in_shape: dict[int, tuple[int, ...]] = {}
    out_shape: dict[int, tuple[int, ...]] = {}

    def pre_hook(module, args):
        L = ord_by_id[id(module)]
        a = args[0]
        A[L] = max(A[L], float(a.detach().abs().max().item()))
        in_shape.setdefault(L, tuple(int(d) for d in a.shape[1:]))

    def fwd_hook(module, args, output):
        L = ord_by_id[id(module)]
        z_abs[L].append(output.detach().abs().reshape(-1).cpu().numpy())
        out_shape.setdefault(L, tuple(int(d) for d in output.shape[1:]))

    handles = []
    for _pos, m in gemm:
        handles.append(m.register_forward_pre_hook(pre_hook))
        handles.append(m.register_forward_hook(fwd_hook))
    try:
        with torch.no_grad():
            for lo, hi in _chunks(inputs.shape[0], batch):
                twin(inputs[lo:hi].to(device))
    finally:
        for h in handles:
            h.remove()
    return A, W, z_abs, in_shape, out_shape


def _subsample(arr: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    if arr.size <= cap:
        return arr
    idx = rng.choice(arr.size, size=cap, replace=False)
    return arr[idx]


def _fidelity(
    twin: nn.Sequential,
    gemm: list[tuple[int, nn.Module]],
    inputs: Tensor,
    A: dict[int, float],
    W: dict[int, float],
    shifts: dict[int, int],
    *,
    batch: int,
    device: str,
) -> dict:
    """Compare the self-contained INT forward to the float twin.

    Argmax agreement + per-layer SQNR (dB) accumulated over the calibration set.
    SQNR_L uses the float twin's ``z_out`` (hooked) paired with the INT dequant.
    """
    children = list(twin.children())
    ord_by_id = {id(m): i for i, (_pos, m) in enumerate(gemm)}
    n_gemm = len(gemm)

    float_zout: dict[int, Tensor] = {}

    def fwd_hook(module, args, output):
        float_zout[ord_by_id[id(module)]] = output.detach()

    signal = {i: 0.0 for i in range(n_gemm)}
    noise = {i: 0.0 for i in range(n_gemm)}
    agree = 0
    total = 0

    handles = [m.register_forward_hook(fwd_hook) for _pos, m in gemm]
    try:
        with torch.no_grad():
            for lo, hi in _chunks(inputs.shape[0], batch):
                xb = inputs[lo:hi].to(device)
                float_zout.clear()
                float_logits = twin(xb)
                int_logits, int_zout = _int_forward(
                    children, ord_by_id, xb, A, W, shifts,
                )
                agree += int(
                    (float_logits.argmax(dim=1) == int_logits.argmax(dim=1))
                    .sum().item()
                )
                total += xb.shape[0]
                for L in range(n_gemm):
                    zf = float_zout[L].double()
                    zi = int_zout[L]
                    signal[L] += float((zf ** 2).sum().item())
                    noise[L] += float(((zf - zi) ** 2).sum().item())
    finally:
        for h in handles:
            h.remove()

    sqnr_db: dict[int, Optional[float]] = {}
    for L in range(n_gemm):
        if noise[L] == 0.0:
            sqnr_db[L] = None  # perfect (integer-exact) — no quant noise
        elif signal[L] == 0.0:
            sqnr_db[L] = float("-inf")
        else:
            sqnr_db[L] = 10.0 * math.log10(signal[L] / noise[L])
    finite = [v for v in sqnr_db.values() if v is not None and math.isfinite(v)]
    return {
        "status": "ok",
        "n_eval": int(total),
        "argmax_agreement": float(agree / total) if total else None,
        "per_layer_sqnr_db": {str(L): sqnr_db[L] for L in range(n_gemm)},
        "min_layer_sqnr_db": (min(finite) if finite else None),
    }


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #
def calibrate(
    model: nn.Sequential,
    inputs: Tensor,
    *,
    model_name: str,
    model_module: Optional[str] = None,
    checkpoint: Optional[str] = None,
    checkpoint_sha: Optional[str] = None,
    input_shape: Optional[tuple[int, ...]] = None,
    seed: int = 20260625,
    sat_target: float = _DEFAULT_SAT_TARGET,
    z_cap: int = _Z_SAMPLE_CAP,
    do_fidelity: bool = True,
    dataset: Optional[str] = None,
    dataset_split: Optional[str] = None,
    batch: int = 64,
    device: str = "cpu",
) -> dict:
    """Calibrate ``model`` on ``inputs`` and return the frozen calib artifact dict.

    ``inputs`` is a ``(N, *input_shape)`` float batch. The model is passed through
    ``to_float_twin`` (Requantize -> Identity, cast float32) so the same
    ``layer_idx -> position`` map holds. Fails loud on < 2 GEMM layers (nothing
    to split / no downstream requant to calibrate).
    """
    twin, n_requant = to_float_twin(model)
    twin.eval().to(device)
    is_sequential = isinstance(twin, nn.Sequential)
    # Stat collection is hook-based and therefore topology-agnostic; only the
    # INT-fidelity chain below needs a positional Sequential.
    gemm = (
        enumerate_sa_layers(twin) if is_sequential
        else list(enumerate_sa_layers_general(twin))
    )
    n_gemm = len(gemm)
    if n_gemm < 2:
        raise ValueError(
            f"calibrate: model has {n_gemm} Conv2d/Linear layer(s); need >= 2 "
            "(the final GEMM has no downstream requant to calibrate)."
        )

    rng = np.random.default_rng(seed)
    A, W, z_abs, in_shape, out_shape = _collect_float_stats(
        twin, gemm, inputs, batch=batch, device=device,
    )

    layers: dict[str, dict] = {}
    shifts: dict[int, int] = {}
    for i, (_pos, m) in enumerate(gemm):
        has_dq = i < n_gemm - 1
        entry: dict = {
            "type": type(m).__name__,
            "A": A[i],
            "W": W[i],
            "has_downstream_requant": has_dq,
            "in_shape": list(in_shape.get(i, ())),
            "out_pre_shape": list(out_shape.get(i, ())),
        }
        if has_dq:
            zi = _subsample(np.concatenate(z_abs[i]), z_cap, rng)
            shift, sat_frac, z_sat = select_shift(
                zi, A[i], W[i], sat_target=sat_target,
            )
            shifts[i] = shift
            entry.update(
                shift=int(shift),
                z_sat=float(z_sat),
                sat_frac=float(sat_frac),
                p999_pre_act=float(np.quantile(zi, 0.999)),
            )
        else:
            # Final GEMM: argmax on raw INT32 psum, no requant / no rail.
            entry.update(shift=None, z_sat=0.0, sat_frac=None, p999_pre_act=None)
        layers[str(i)] = entry

    if do_fidelity and not is_sequential:
        raise ValueError(
            "calibrate: the INT-fidelity chain replays the model as a linear "
            "sequence of ops, which cannot express a residual skip. This model "
            f"is {type(twin).__name__}, not nn.Sequential. Re-run with "
            "--no-fidelity (A/W/z_sat/shift are collected by hooks and are "
            "unaffected); the shifts should then be sanity-checked against the "
            "Phase-1 hand-tuned values before use."
        )
    if do_fidelity:
        fidelity = _fidelity(
            twin, gemm, inputs, A, W, shifts, batch=batch, device=device,
        )
    else:
        fidelity = {"status": "skipped", "reason": "do_fidelity=False"}

    return {
        "schema": _SCHEMA,
        "model": model_name,
        "model_module": model_module,
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha,
        "input_shape": list(input_shape) if input_shape is not None else None,
        "n_calib": int(inputs.shape[0]),
        "dataset": dataset,
        "dataset_split": dataset_split,
        "int8_max": _INT8_MAX,
        "sat_target": float(sat_target),
        "n_requantize_stripped": int(n_requant),
        "layers": layers,
        "fidelity": fidelity,
        "provenance": {
            "created_by": "phase2.calibrate",
            "seed": int(seed),
            "git_sha": _git_sha(),
        },
    }


# --------------------------------------------------------------------------- #
# CLI shell                                                                   #
# --------------------------------------------------------------------------- #
def _git_sha() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=str(Path(__file__).resolve().parent),
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_model(model_module: str, checkpoint: Optional[str]) -> nn.Module:
    """Import ``mod:Callable`` -> nn.Module, optionally load a checkpoint.

    Mirrors ``model_io.load_model``.
    """
    import importlib

    if ":" not in model_module:
        raise ValueError(f"--model-module must be 'mod:Callable', got {model_module!r}")
    mod_path, fn_name = model_module.split(":", 1)
    ctor = getattr(importlib.import_module(mod_path), fn_name)
    model = ctor()
    if not isinstance(model, nn.Module):
        raise TypeError(
            f"{model_module}: expected nn.Module, got {type(model).__name__}"
        )
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
    return model


def _parse_input_shape(spec: str) -> tuple[int, ...]:
    dims = tuple(int(p) for p in spec.split(","))
    if len(dims) != 3 or any(d <= 0 for d in dims):
        raise ValueError(f"--input-shape must be 3 positive ints 'C,H,W', got {spec!r}")
    return dims


def _draw_inputs(
    args: argparse.Namespace, input_shape: tuple[int, ...], rng: np.random.Generator,
) -> Tensor:
    """Collect ``--n-calib`` calibration inputs (real if ``--dataset`` else synthetic)."""
    n = int(args.n_calib)
    if args.dataset is not None:
        from phase2.dataset import make_image_dataset

        ds = make_image_dataset(
            getattr(args, "dataset_name", "gtsrb"), args.dataset,
            split=args.dataset_split,
        )
        xs = [ds.sample(rng)[0] for _ in range(n)]
        return torch.cat(xs, dim=0)
    arr = rng.standard_normal(size=(n, *input_shape)).astype(np.float32)
    return torch.from_numpy(arr)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="phase2.calibrate",
        description="PTQ calibration -> runs/calib/<model>_<sha8>.calib.json "
                    "(A, W, shift, z_sat per layer).",
    )
    p.add_argument("--model-module", required=True,
                   help="'mod:Callable' returning nn.Sequential")
    p.add_argument("--checkpoint", default=None,
                   help="trained .pt/.pth; random init (fidelity meaningless) if absent")
    p.add_argument("--model-name", default="traffic_sign_net",
                   help="artifact model name (library dir / filename stem)")
    p.add_argument("--input-shape", default="3,32,32", help="'C,H,W'")
    p.add_argument("--dataset", default=None,
                   help="dataset root directory; synthetic random inputs if absent")
    p.add_argument("--dataset-name", default="gtsrb",
                   choices=("gtsrb", "mnist", "cifar10", "cifar10_oval", "cifar10_colt", "speech_commands"),
                   help="which dataset lives under --dataset (default gtsrb)")
    p.add_argument("--dataset-split", default="train", choices=("train", "test"))
    p.add_argument("--n-calib", type=int, default=_DEFAULT_N_CALIB)
    p.add_argument("--sat-target", type=float, default=_DEFAULT_SAT_TARGET,
                   help="max saturation fraction for the min-shift criterion")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260625)
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-fidelity", action="store_true",
                   help="skip the INT-forward fidelity block")
    p.add_argument("--output", default=None,
                   help="artifact path; default runs/calib/<model>_<sha8>.calib.json")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    input_shape = _parse_input_shape(args.input_shape)

    if args.checkpoint is None:
        print("WARNING: no --checkpoint; random-init model — fidelity numbers "
              "are meaningless (structural smoke only).", file=sys.stderr)
        sha_full, sha8 = None, "nockpt00"
    else:
        sha_full = _sha256_file(args.checkpoint)
        sha8 = sha_full[:8]

    model = _load_model(args.model_module, args.checkpoint)
    rng = np.random.default_rng(args.seed)
    inputs = _draw_inputs(args, input_shape, rng)

    artifact = calibrate(
        model, inputs,
        model_name=args.model_name, model_module=args.model_module,
        checkpoint=args.checkpoint, checkpoint_sha=sha_full,
        input_shape=input_shape, seed=args.seed, sat_target=args.sat_target,
        do_fidelity=not args.no_fidelity, dataset=args.dataset,
        dataset_split=(args.dataset_split if args.dataset else None),
        batch=args.batch, device=args.device,
    )

    out = (Path(args.output) if args.output is not None
           else Path("runs/calib") / f"{args.model_name}_{sha8}.calib.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2))

    print(f"wrote {out}")
    for L, e in artifact["layers"].items():
        if e["has_downstream_requant"]:
            print(f"  L{L} {e['type']:<7} A={e['A']:.4f} W={e['W']:.4f} "
                  f"shift={e['shift']} z_sat={e['z_sat']:.4f} "
                  f"sat={e['sat_frac']:.4%}")
        else:
            print(f"  L{L} {e['type']:<7} A={e['A']:.4f} W={e['W']:.4f} "
                  f"(final, no requant)")
    fid = artifact["fidelity"]
    if fid.get("status") == "ok":
        print(f"  fidelity: argmax_agree={fid['argmax_agreement']:.4f} "
              f"min_SQNR={fid['min_layer_sqnr_db']} dB (n={fid['n_eval']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
