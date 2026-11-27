"""Gate 6 - End-to-end multi-layer CNN forward pass on the SA, per-layer
bit-exact vs PyTorch reference.

Runs each model through `run_model_pytorch` and `run_model_sa` and compares
the INT32 pre-activation tensor produced by every Conv2d / Linear layer in
the network, plus the final logits.

This validates the rule-04 "model-agnostic for CNN classifiers" requirement:
the SA framework must accept any nn.Sequential built from
{Conv2d, Linear, ReLU, MaxPool2d, Flatten, Requantize} without per-arch code.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch.nn as nn

from phase1.constants import INT8_MAX, INT8_MIN
from phase1.model_runner import run_model_pytorch, run_model_sa
from phase1.sample_models import lenet_like, small_cifar


PHASE1_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = PHASE1_ROOT / "runs" / "gate6"


def _stimulus_int8(shape, seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(low=INT8_MIN, high=INT8_MAX + 1, size=shape, dtype=np.int32)
    while np.any(x == 0):
        mask = x == 0
        x = np.where(
            mask,
            rng.integers(low=INT8_MIN, high=INT8_MAX + 1, size=shape, dtype=np.int32),
            x,
        )
    return x.astype(np.int8)


def _matrix_to_str(M, indent="  "):
    if M.ndim == 0:
        return indent + str(int(M))
    if M.ndim == 1:
        M = M.reshape(1, -1)
    if M.size == 0:
        return indent + "(empty)"
    width = max(len(str(int(v))) for v in M.ravel())
    return "\n".join(
        indent + " ".join(f"{int(v):>{width}d}" for v in row) for row in M
    )


def _stats_str(layer_name, layer_obj, sa_t, torch_t):
    diff = sa_t.astype(np.int64) - torch_t.astype(np.int64)
    max_d = int(np.max(np.abs(diff)))
    ok = max_d == 0
    return ok, max_d, (
        f"{layer_name:32s} {type(layer_obj).__name__:18s} "
        f"shape={str(sa_t.shape):24s} "
        f"min={int(sa_t.min()):>8d} max={int(sa_t.max()):>8d} "
        f"max|SA-torch|={max_d:<6d} {'PASS' if ok else 'FAIL'}"
    )


def _write_log(log_path, name, model, x, pre_acts_sa, pre_acts_torch, final_sa, final_torch):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    all_ok = True
    with log_path.open("w") as f:
        f.write(f"=== {name} ===\n")
        f.write(f"input shape: {x.shape}, dtype: {x.dtype}\n\n")
        f.write("Model architecture:\n")
        for i, layer in enumerate(model):
            f.write(f"  [{i:02d}] {layer}\n")
        f.write("\n")
        f.write("--- Per-layer pre-activation comparison (SA vs PyTorch) ---\n")

        # Index layer objects by their key in pre_acts dict.
        name_to_layer = {}
        for i, layer in enumerate(model):
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                name_to_layer[f"L{i:02d}_{type(layer).__name__}"] = layer

        for layer_name in pre_acts_sa.keys():
            layer_obj = name_to_layer[layer_name]
            sa_t = pre_acts_sa[layer_name]
            torch_t = pre_acts_torch[layer_name]
            ok, max_d, line = _stats_str(layer_name, layer_obj, sa_t, torch_t)
            f.write(line + "\n")
            all_ok &= ok

        # Final logits.
        diff = final_sa.astype(np.int64) - final_torch.astype(np.int64)
        max_d = int(np.max(np.abs(diff)))
        ok = max_d == 0
        all_ok &= ok
        f.write(
            f"\nFINAL OUTPUT  shape={final_sa.shape} dtype={final_sa.dtype} "
            f"max|SA-torch|={max_d}  {'PASS' if ok else 'FAIL'}\n"
        )

        # Show final logits (full).
        f.write("\n--- Final logits ---\n")
        f.write("PyTorch:\n")
        f.write(_matrix_to_str(final_torch) + "\n")
        f.write("SA:\n")
        f.write(_matrix_to_str(final_sa) + "\n")
        f.write("Diff (SA - PyTorch):\n")
        f.write(_matrix_to_str((final_sa.astype(np.int32) - final_torch.astype(np.int32))) + "\n")

        # Detailed per-layer diff for any mismatch.
        first_mismatch = None
        for layer_name in pre_acts_sa.keys():
            sa_t = pre_acts_sa[layer_name]
            torch_t = pre_acts_torch[layer_name]
            diff_layer = sa_t.astype(np.int64) - torch_t.astype(np.int64)
            if np.any(diff_layer != 0):
                idxs = np.argwhere(diff_layer != 0)
                first = tuple(int(v) for v in idxs[0])
                first_mismatch = (
                    layer_name,
                    first,
                    int(sa_t[first]),
                    int(torch_t[first]),
                )
                break
        if first_mismatch is not None:
            f.write(
                f"\nFirst per-layer divergence: {first_mismatch[0]} at index "
                f"{first_mismatch[1]}: SA={first_mismatch[2]}, "
                f"PyTorch={first_mismatch[3]}\n"
            )

    return all_ok


@pytest.fixture(scope="session", autouse=True)
def _prepare_log_dir():
    if LOG_ROOT.exists():
        shutil.rmtree(LOG_ROOT)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "_summary.txt").write_text("Gate 6 - End-to-end CNN models\n\n")
    yield


# (model_builder, input_shape, model_name, PE_R, PE_C, seed)
SCENARIOS = [
    (lenet_like,  (1, 1, 8, 8),    "lenet_like",  4, 4, 0),
    (lenet_like,  (1, 1, 8, 8),    "lenet_like",  4, 4, 1),
    (lenet_like,  (1, 1, 8, 8),    "lenet_like",  8, 8, 0),
    (small_cifar, (1, 3, 12, 12),  "small_cifar", 4, 4, 0),
    (small_cifar, (1, 3, 12, 12),  "small_cifar", 8, 8, 0),
]


@pytest.mark.parametrize(
    "model_fn,input_shape,model_name,R,C,seed",
    SCENARIOS,
    ids=[f"{s[2]}_PE{s[3]}x{s[4]}_seed{s[5]}" for s in SCENARIOS],
)
def test_gate6_model_forward(model_fn, input_shape, model_name, R, C, seed, tmp_path):
    model = model_fn(seed=seed)
    x = _stimulus_int8(input_shape, seed=seed + 100)

    # PyTorch path: fast (no iverilog).
    pre_acts_torch, final_torch = run_model_pytorch(model, x)

    # SA path: heavy lifting.
    pre_acts_sa, final_sa = run_model_sa(
        model, x, pe_rows=R, pe_cols=C, work_dir=tmp_path
    )

    name = f"{model_name}_PE{R}x{C}_seed{seed}"
    log_path = LOG_ROOT / f"{name}.log"
    all_ok = _write_log(
        log_path, name, model, x, pre_acts_sa, pre_acts_torch, final_sa, final_torch
    )

    # Summary line: one row per scenario, including per-layer max diff.
    layer_diffs = []
    for layer_name in pre_acts_sa.keys():
        diff = (
            pre_acts_sa[layer_name].astype(np.int64)
            - pre_acts_torch[layer_name].astype(np.int64)
        )
        layer_diffs.append(int(np.max(np.abs(diff))))
    final_diff = int(np.max(np.abs(final_sa.astype(np.int64) - final_torch.astype(np.int64))))
    line = (
        f"{name:38s}  "
        f"per_layer_max|diff|={layer_diffs} "
        f"final_max|diff|={final_diff} "
        f"{'PASS' if all_ok else 'FAIL'}"
    )
    with (LOG_ROOT / "_summary.txt").open("a") as f:
        f.write(line + "\n")
    print("\n" + line)

    if not all_ok:
        pytest.fail(
            f"[{name}] mismatch in pre-activations or final logits. "
            f"See {log_path}"
        )
