"""Gate 8 — Active Cycle Profiling on the three locked production models.

Runs `profile_model(...)` for every (model, dataflow) combination at the
model's locked PE-array size, captures the per-Conv/Linear T_maps, and
verifies:

  1. Each layer's SA output equals the PyTorch F.conv2d / F.linear reference
     bit-exact (the captured-input mechanism + SA + post-bias must be
     mathematically identical).
  2. Each layer has at least one active cycle (model is not all-zero).
  3. total_active(layer) <= M * K * N (upper bound from theoretical GEMM
     count). The actual count is typically less because post-ReLU
     activations contain zeros that the SA correctly identifies as inactive
     MACs — that gap is the whole point of Algorithm 1.
  4. The T_map JSON is written under runs/tmaps/<model>_<dataflow>_PE<r>x<c>/
     for every layer.

Output: persistent T_map JSONs + one summary line per model/dataflow combo
in runs/tmaps/_summary.txt.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from phase1.constants import INT8_MAX, INT8_MIN
from phase1.dataflows import IS, OS, WS
from phase1.models import (
    INPUT_SHAPE,
    PE_LOCK,
    alexnet,
    cifar_base_kw,
    cifar_colt,
    cifar_deep_kw,
    cifar_wide_kw,
    kws_cnn,
    resnet8,
    lenet5,
    small_resnet,
    traffic_sign_net,
    vgg16,
)
from phase1.profiling.model_profile import profile_model


PHASE1_ROOT = Path(__file__).resolve().parent.parent
# TMAP_ROOT writes the T_maps elsewhere (a run directory) instead of the committed tree.
LOG_ROOT = Path(os.environ.get("TMAP_ROOT", PHASE1_ROOT / "runs" / "tmaps"))


MODEL_CTORS = {
    "lenet5": lenet5,
    "traffic_sign_net": traffic_sign_net,
    "small_resnet": small_resnet,
    "cifar_wide_kw": cifar_wide_kw,
    "cifar_base_kw": cifar_base_kw,
    "cifar_deep_kw": cifar_deep_kw,
    "cifar_colt": cifar_colt,
    "resnet8": resnet8,
    "alexnet": alexnet,
    "kws_cnn": kws_cnn,
    "vgg16": vgg16,
}


def _stimulus_int8(shape: tuple[int, ...], seed: int) -> np.ndarray:
    """Random non-zero INT8 stimulus (rule 08: zero stimuli mask multiplier bugs)."""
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


SCENARIOS = [
    # (model_name, dataflow, seed)
    ("lenet5", WS, 0),
    ("lenet5", IS, 0),
    ("lenet5", OS, 0),

    ("traffic_sign_net", WS, 0),
    ("traffic_sign_net", IS, 0),
    ("traffic_sign_net", OS, 0),

    ("small_resnet", WS, 0),
    ("small_resnet", IS, 0),
    ("small_resnet", OS, 0),

    ("cifar_wide_kw", WS, 0),
    ("cifar_wide_kw", IS, 0),
    ("cifar_wide_kw", OS, 0),

    ("cifar_base_kw", WS, 0),
    ("cifar_base_kw", IS, 0),
    ("cifar_base_kw", OS, 0),

    ("cifar_deep_kw", WS, 0),
    ("cifar_deep_kw", IS, 0),
    ("cifar_deep_kw", OS, 0),

    ("cifar_colt", WS, 0),
    ("cifar_colt", IS, 0),
    ("cifar_colt", OS, 0),

    ("resnet8", WS, 0),
    ("resnet8", IS, 0),
    ("resnet8", OS, 0),

    ("alexnet", WS, 0),
    ("alexnet", IS, 0),
    ("alexnet", OS, 0),

    ("kws_cnn", WS, 0),
    ("kws_cnn", IS, 0),
    ("kws_cnn", OS, 0),

    ("vgg16", WS, 0),
    ("vgg16", IS, 0),
    ("vgg16", OS, 0),
]


@pytest.fixture(scope="session", autouse=True)
def _prepare_log_dir():
    # Do NOT wipe LOG_ROOT — the T_maps under it are committed deliverables.
    # A partial pytest run (e.g. `-k lenet5`) must not delete the other
    # combos' artifacts. Only reset the per-session summary file; each test
    # overwrites its own combo subdirectory via profile_model(out_dir=...).
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "_summary.txt").write_text(
        "Gate 8 - Production-model Active Cycle Profiling\n\n"
        "model           dataflow PE       layer_idx layer_type      gemm(M,K,N)       active/expected   density  bit_exact\n"
    )
    yield


def _write_per_layer_log(log_path: Path, profile) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as f:
        f.write(f"=== {profile.model_name} | {profile.dataflow} | "
                f"PE={profile.pe_rows}x{profile.pe_cols} ===\n")
        f.write(f"input_shape = {profile.input_shape}\n")
        f.write(f"n_layers    = {len(profile.layers)}\n\n")
        for L in profile.layers:
            f.write(
                f"L{L.layer_idx:02d}  {L.layer_type:7s}  name='{L.layer_name}'\n"
                f"    in_shape  = {L.in_shape}\n"
                f"    out_shape = {L.out_shape}\n"
                f"    GEMM(M,K,N) = ({L.gemm_M}, {L.gemm_K}, {L.gemm_N})\n"
                f"    active = {L.total_active}  (upper bound M*K*N = {L.expected_active})\n"
                f"    density(active / M*K*N) = {L.total_active / max(1, L.expected_active):.2%}\n"
                f"    bit_exact_vs_PyTorch = {L.bit_exact}\n"
                f"    tmap_path = {L.tmap_path}\n\n"
            )


@pytest.mark.parametrize(
    "model_name,dataflow,seed",
    SCENARIOS,
    ids=[f"{s[0]}_{s[1].name}_seed{s[2]}" for s in SCENARIOS],
)
def test_gate8_model_profile(model_name, dataflow, seed, tmp_path):
    pe_rows, pe_cols = PE_LOCK[model_name]
    # GATE8_PE=16 profiles on a 16x16 array instead of the model's locked size (larger-array libraries).
    if os.environ.get("GATE8_PE"):
        pe_rows = pe_cols = int(os.environ["GATE8_PE"])
    input_shape = INPUT_SHAPE[model_name]

    model = MODEL_CTORS[model_name](seed=seed)
    x_np = _stimulus_int8(input_shape, seed=seed + 100)
    x = torch.from_numpy(x_np.astype(np.float32))

    combo_tag = f"{model_name}_{dataflow.name}_PE{pe_rows}x{pe_cols}"
    out_dir = LOG_ROOT / combo_tag
    # GATE8_LAYERS="3,4" profiles only those layers (one array task per layer of a big model).
    only = ({int(v) for v in os.environ["GATE8_LAYERS"].split(",")} if os.environ.get("GATE8_LAYERS") else None)

    profile = profile_model(
        model, x,
        model_name=model_name,
        dataflow=dataflow,
        pe_rows=pe_rows, pe_cols=pe_cols,
        work_dir=tmp_path,
        out_dir=out_dir,
        only=only,
    )

    if only is not None and {L.layer_idx for L in profile.layers} != only:
        pytest.fail(f"[{combo_tag}] GATE8_LAYERS={sorted(only)} profiled {[L.layer_idx for L in profile.layers]}")

    # Per-combo readable log.
    _write_per_layer_log(out_dir / ("_layers.log" if only is None else
                                    "_layers_L" + "_".join(f"{i:02d}" for i in sorted(only)) + ".log"), profile)

    # Append summary lines for this combo.
    summary_lines = []
    bad_layers = []
    for L in profile.layers:
        line = (
            f"{model_name:15s} {dataflow.name:8s} {pe_rows}x{pe_cols:<5} "
            f"L{L.layer_idx:02d}      {L.layer_type:7s} "
            f"({L.gemm_M:6d},{L.gemm_K:6d},{L.gemm_N:5d}) "
            f"{L.total_active:>10d}/{L.expected_active:<10d} "
            f"{L.total_active / max(1, L.expected_active):.2%}      "
            f"{'OK' if L.bit_exact else 'FAIL'}"
        )
        summary_lines.append(line)

        # Per-layer pass conditions.
        if not L.bit_exact:
            bad_layers.append(f"L{L.layer_idx} ({L.layer_type}): SA != PyTorch reference")
        if L.total_active == 0:
            bad_layers.append(f"L{L.layer_idx} ({L.layer_type}): zero active cycles")
        if L.total_active > L.expected_active:
            bad_layers.append(
                f"L{L.layer_idx} ({L.layer_type}): "
                f"total_active={L.total_active} > M*K*N={L.expected_active}"
            )

    with (LOG_ROOT / "_summary.txt").open("a") as f:
        for line in summary_lines:
            f.write(line + "\n")

    print(f"\n--- {combo_tag} ---")
    for line in summary_lines:
        print(line)

    if bad_layers:
        pytest.fail(
            f"[{combo_tag}] {len(bad_layers)} bad layer(s):\n  "
            + "\n  ".join(bad_layers)
            + f"\nSee {out_dir / '_layers.log'}"
        )
