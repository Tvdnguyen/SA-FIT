"""Gate 6 (IS dataflow) - End-to-end CNN forward pass on the IS systolic
array, per-layer bit-exact vs PyTorch reference.

Reuses the sample models (`lenet_like`, `small_cifar`) defined for the WS gate,
but runs the SA path with `run_model_sa(..., dataflow=IS)`. Both Conv2d and
Linear layers are dispatched through the IS plugin -> IS.matmul -> tb_sa_is.v.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch.nn as nn

from phase1.constants import INT8_MAX, INT8_MIN
from phase1.dataflows import IS
from phase1.model_runner import run_model_pytorch, run_model_sa
from phase1.sample_models import lenet_like, small_cifar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gate6_models import _matrix_to_str, _stats_str  # type: ignore[import-not-found]


PHASE1_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = PHASE1_ROOT / "runs" / "gate6_is"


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


def _write_log(log_path, name, model, x, pre_acts_sa, pre_acts_torch, final_sa, final_torch):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    all_ok = True
    with log_path.open("w") as f:
        f.write(f"=== {name} ===\n")
        f.write("dataflow: IS\n")
        f.write(f"input shape: {x.shape}, dtype: {x.dtype}\n\n")
        f.write("Model architecture:\n")
        for i, layer in enumerate(model):
            f.write(f"  [{i:02d}] {layer}\n")
        f.write("\n")
        f.write("--- Per-layer pre-activation comparison (SA(IS) vs PyTorch) ---\n")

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

        diff = final_sa.astype(np.int64) - final_torch.astype(np.int64)
        max_d = int(np.max(np.abs(diff)))
        ok = max_d == 0
        all_ok &= ok
        f.write(
            f"\nFINAL OUTPUT  shape={final_sa.shape} dtype={final_sa.dtype} "
            f"max|SA-torch|={max_d}  {'PASS' if ok else 'FAIL'}\n"
        )

        f.write("\n--- Final logits ---\n")
        f.write("PyTorch:\n")
        f.write(_matrix_to_str(final_torch) + "\n")
        f.write("SA(IS):\n")
        f.write(_matrix_to_str(final_sa) + "\n")
        f.write("Diff (SA - PyTorch):\n")
        f.write(_matrix_to_str((final_sa.astype(np.int32) - final_torch.astype(np.int32))) + "\n")

    return all_ok


@pytest.fixture(scope="session", autouse=True)
def _prepare_log_dir():
    if LOG_ROOT.exists():
        shutil.rmtree(LOG_ROOT)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "_summary.txt").write_text("Gate 6 (IS) - End-to-end CNN models on IS SA\n\n")
    yield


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
def test_gate6_is_model_forward(model_fn, input_shape, model_name, R, C, seed, tmp_path):
    model = model_fn(seed=seed)
    x = _stimulus_int8(input_shape, seed=seed + 100)

    pre_acts_torch, final_torch = run_model_pytorch(model, x)
    pre_acts_sa, final_sa = run_model_sa(
        model, x, pe_rows=R, pe_cols=C, work_dir=tmp_path,
        dataflow=IS,
    )

    name = f"{model_name}_IS_PE{R}x{C}_seed{seed}"
    log_path = LOG_ROOT / f"{name}.log"
    all_ok = _write_log(
        log_path, name, model, x, pre_acts_sa, pre_acts_torch, final_sa, final_torch
    )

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
            f"[{name}] mismatch in pre-activations or final logits. See {log_path}"
        )
