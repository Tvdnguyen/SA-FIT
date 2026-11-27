"""Gate 5 - Linear (FC) via tiled WS GEMM, bit-exact vs PyTorch and numpy.

Three references per scenario:
  - SA result   : `linear_via_sa(...)` -> tiled WS sim
  - numpy ref   : `input.int32 @ weight.int32.T + bias`
  - PyTorch ref : `F.linear(input.float(), weight.float(), bias.float())`, cast to int32

All three must match bit-exact.

Includes one scenario with N > max_m_tile (=64) to exercise M-chunking inside
`ws_matmul`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from phase1.constants import INT8_MAX, INT8_MIN
from phase1.linear import linear_via_sa


PHASE1_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = PHASE1_ROOT / "runs" / "gate5"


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


def _stimulus_bias(out_features, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(low=-1000, high=1001, size=(out_features,), dtype=np.int32)


def numpy_linear_reference(input_t, weight, bias):
    out = input_t.astype(np.int32) @ weight.astype(np.int32).T
    if bias is not None:
        out = out + bias.astype(np.int32).reshape(1, -1)
    return out


def pytorch_linear_reference(input_t, weight, bias):
    inp = torch.from_numpy(input_t.astype(np.float32))
    w = torch.from_numpy(weight.astype(np.float32))
    b = torch.from_numpy(bias.astype(np.float32)) if bias is not None else None
    out = F.linear(inp, w, b)
    return out.to(torch.int32).numpy()


# (N, in_features, out_features, with_bias, PE_R, PE_C, seed)
SCENARIOS = [
    # Minimal / single tile
    (1, 4, 4, True,  4, 4, 0),
    (1, 4, 4, False, 4, 4, 0),

    # in_features is a multiple of PE_ROWS
    (1, 8, 4, True,  4, 4, 0),
    (1, 16, 4, True, 4, 4, 0),
    (1, 32, 4, True, 4, 4, 0),

    # out_features is a multiple of PE_COLS
    (1, 4, 8, True,  4, 4, 0),
    (1, 4, 16, True, 4, 4, 0),

    # Both multiples
    (1, 8, 8, True,  4, 4, 0),
    (1, 16, 16, True, 4, 4, 0),
    (1, 32, 32, True, 4, 4, 0),

    # in_features tail (needs K-pad)
    (1, 7, 4, True,  4, 4, 0),
    (1, 9, 4, True,  4, 4, 0),
    (1, 17, 4, True, 4, 4, 0),

    # out_features tail (needs N-pad)
    (1, 4, 7, True,  4, 4, 0),
    (1, 4, 9, True,  4, 4, 0),
    (1, 4, 13, True, 4, 4, 0),

    # Both tails
    (1, 7, 13, True, 4, 4, 0),
    (1, 11, 17, True, 4, 4, 0),

    # Realistic CNN-tail shapes
    (1, 64, 10, True, 4, 4, 0),   # MNIST-ish classifier head
    (1, 128, 32, True, 4, 4, 0),
    (1, 32, 10, True, 4, 4, 0),

    # Batched inference
    (4, 8, 4, True,  4, 4, 0),
    (4, 32, 10, True, 4, 4, 0),
    (16, 32, 10, True, 4, 4, 0),
    (16, 64, 10, True, 4, 4, 0),

    # Asymmetric PE
    (1, 8, 8, True, 4, 8, 0),
    (1, 8, 8, True, 8, 4, 0),

    # 8x8 PE
    (1, 8, 8, True,  8, 8, 0),
    (1, 32, 16, True, 8, 8, 0),
    (4, 64, 10, True, 8, 8, 0),

    # M-chunking: N > max_m_tile (64). Use small in/out to keep runtime down.
    (96, 4, 4, True, 4, 4, 0),

    # Different seed sweeps to catch corner-case stimuli
    (1, 32, 10, True, 4, 4, 1),
    (1, 32, 10, True, 4, 4, 2),
    (4, 16, 8, False, 4, 4, 0),
]


def _matrix_to_str(M, indent="  "):
    if M.size == 0:
        return indent + "(empty)"
    width = max(len(str(int(v))) for v in M.ravel())
    return "\n".join(
        indent + " ".join(f"{int(v):>{width}d}" for v in row) for row in M
    )


def _write_log(log_path, name, cfg_str, O_np, O_torch, O_sa):
    diff_np = O_sa.astype(np.int64) - O_np.astype(np.int64)
    diff_torch = O_sa.astype(np.int64) - O_torch.astype(np.int64)
    ok_np = bool(np.array_equal(O_sa, O_np))
    ok_torch = bool(np.array_equal(O_sa, O_torch))
    ok_npt = bool(np.array_equal(O_np, O_torch))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as f:
        f.write(f"=== {name} ===\n")
        f.write(f"config: {cfg_str}\n")
        f.write(f"output shape: {O_np.shape}\n\n")
        f.write("--- bit-exact verdicts ---\n")
        f.write(f"SA  vs numpy   : {'PASS' if ok_np else 'FAIL'}\n")
        f.write(f"SA  vs PyTorch : {'PASS' if ok_torch else 'FAIL'}\n")
        f.write(f"numpy vs PyTorch (ref-vs-ref sanity): {'PASS' if ok_npt else 'FAIL'}\n")
        f.write(
            f"max|SA-numpy|   = {int(np.max(np.abs(diff_np)))}\n"
            f"max|SA-PyTorch| = {int(np.max(np.abs(diff_torch)))}\n\n"
        )
        if not ok_np:
            idxs = np.argwhere(diff_np != 0)
            first = tuple(int(v) for v in idxs[0])
            f.write(
                f"first SA-vs-numpy divergence at {first}: "
                f"SA={int(O_sa[first])}, numpy={int(O_np[first])}\n"
            )
        if not ok_torch:
            idxs = np.argwhere(diff_torch != 0)
            first = tuple(int(v) for v in idxs[0])
            f.write(
                f"first SA-vs-PyTorch divergence at {first}: "
                f"SA={int(O_sa[first])}, PyTorch={int(O_torch[first])}\n"
            )

        # Output preview (full when small, otherwise first 8 rows / first 16 cols).
        N, out_features = O_np.shape
        max_rows_shown = min(N, 8)
        max_cols_shown = min(out_features, 16)
        truncated = N > max_rows_shown or out_features > max_cols_shown
        slc = (slice(0, max_rows_shown), slice(0, max_cols_shown))
        f.write(
            f"\n--- output[{slc[0].stop} rows x {slc[1].stop} cols"
            + (" (truncated)" if truncated else "")
            + "] ---\n"
        )
        f.write("numpy:\n");   f.write(_matrix_to_str(O_np[slc])   + "\n\n")
        f.write("PyTorch:\n"); f.write(_matrix_to_str(O_torch[slc]) + "\n\n")
        f.write("SA:\n");      f.write(_matrix_to_str(O_sa[slc])   + "\n\n")
        f.write("Diff (SA - numpy):\n")
        f.write(_matrix_to_str(diff_np[slc].astype(np.int32)) + "\n")
    return ok_np and ok_torch


@pytest.fixture(scope="session", autouse=True)
def _prepare_log_dir():
    if LOG_ROOT.exists():
        shutil.rmtree(LOG_ROOT)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "_summary.txt").write_text("Gate 5 - Linear via WS SA\n\n")
    yield


@pytest.mark.parametrize(
    "N,in_f,out_f,with_bias,R,C,seed",
    SCENARIOS,
    ids=lambda v: str(v),
)
def test_gate5_linear(N, in_f, out_f, with_bias, R, C, seed, tmp_path):
    input_t = _stimulus_int8((N, in_f), seed=seed)
    weight = _stimulus_int8((out_f, in_f), seed=seed + 1000)
    bias = _stimulus_bias(out_f, seed=seed + 2000) if with_bias else None

    O_np = numpy_linear_reference(input_t, weight, bias)
    O_torch = pytorch_linear_reference(input_t, weight, bias)
    O_sa = linear_via_sa(
        input_t, weight, bias,
        pe_rows=R, pe_cols=C, work_dir=tmp_path,
    )

    cfg_str = (
        f"N={N} in={in_f} out={out_f} bias={with_bias} PE={R}x{C} seed={seed}"
    )
    name = (
        f"linear_N{N}_in{in_f}_out{out_f}_b{int(with_bias)}_PE{R}x{C}_seed{seed}"
    )
    log_path = LOG_ROOT / f"{name}.log"
    ok = _write_log(log_path, name, cfg_str, O_np, O_torch, O_sa)

    diff_np_max = int(np.max(np.abs(O_sa.astype(np.int64) - O_np.astype(np.int64))))
    diff_t_max = int(np.max(np.abs(O_sa.astype(np.int64) - O_torch.astype(np.int64))))
    line = (
        f"{name:60s}  max|SA-np|={diff_np_max:<6d} "
        f"max|SA-torch|={diff_t_max:<6d} {'PASS' if ok else 'FAIL'}"
    )
    with (LOG_ROOT / "_summary.txt").open("a") as f:
        f.write(line + "\n")
    print("\n" + line)

    if not np.array_equal(O_sa, O_np):
        idxs = np.argwhere(O_sa.astype(np.int64) - O_np.astype(np.int64) != 0)
        first = tuple(int(v) for v in idxs[0])
        pytest.fail(
            f"[{name}] SA vs numpy mismatch at {first}: "
            f"SA={int(O_sa[first])}, numpy={int(O_np[first])}\nSee {log_path}"
        )
    if not np.array_equal(O_sa, O_torch):
        idxs = np.argwhere(O_sa.astype(np.int64) - O_torch.astype(np.int64) != 0)
        first = tuple(int(v) for v in idxs[0])
        pytest.fail(
            f"[{name}] SA vs PyTorch mismatch at {first}: "
            f"SA={int(O_sa[first])}, PyTorch={int(O_torch[first])}\nSee {log_path}"
        )
