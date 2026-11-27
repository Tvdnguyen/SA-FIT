"""Gate 4 (IS dataflow) - Conv2d via im2col + tiled IS GEMM, bit-exact vs
PyTorch and numpy.

Reuses the WS Gate 4 reference functions (`numpy_conv2d_reference`,
`pytorch_conv2d_reference`) -- those are dataflow-agnostic numpy / PyTorch
computations. The SA path goes through `conv2d_via_sa(..., dataflow=IS)`,
which routes the underlying GEMM through `IS.matmul` -> tb_sa_is.v.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from phase1.constants import INT8_MAX, INT8_MIN
from phase1.conv2d import conv2d_via_sa
from phase1.dataflows import IS

# Pull dataflow-agnostic reference functions from the WS test module.
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gate4_conv2d import (  # type: ignore[import-not-found]
    numpy_conv2d_reference,
    pytorch_conv2d_reference,
)


PHASE1_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = PHASE1_ROOT / "runs" / "gate4_is"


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


def _stimulus_bias(C_out, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(low=-1000, high=1001, size=(C_out,), dtype=np.int32)


# Same scenarios as Gate 4 WS — proves the same Conv configurations work on IS.
SCENARIOS = [
    (1, 3, 4, 4, 4, 1, 1, 1, 0, True,  4, 4, 0),
    (1, 4, 8, 8, 8, 1, 1, 1, 0, False, 4, 4, 0),
    (1, 3, 8, 8, 4, 3, 3, 1, 0, True,  4, 4, 0),
    (1, 3, 8, 8, 4, 3, 3, 1, 0, True,  4, 4, 1),
    (1, 3, 8, 8, 4, 3, 3, 1, 1, True,  4, 4, 0),
    (1, 3, 8, 8, 4, 3, 3, 1, 1, False, 4, 4, 0),
    (1, 3, 8, 8, 4, 3, 3, 2, 1, True,  4, 4, 0),
    (1, 3, 8, 8, 4, 3, 3, 2, 0, False, 4, 4, 0),
    (1, 3, 8, 8, 4, 5, 5, 1, 0, True,  4, 4, 0),
    (1, 3, 8, 8, 4, 5, 5, 1, 2, True,  4, 4, 0),
    (1, 8, 8, 8, 4, 3, 3, 1, 1, True,  4, 4, 0),
    (1, 16, 4, 4, 8, 3, 3, 1, 1, True, 4, 4, 0),
    (1, 3, 8, 8, 8, 3, 3, 1, 1, True,  4, 8, 0),
    (1, 3, 8, 8, 4, 3, 3, 1, 1, True,  8, 4, 0),
    (1, 3, 8, 8, 8, 3, 3, 1, 1, True,  8, 8, 0),
    (1, 3, 6, 10, 4, 3, 3, 1, 1, True, 4, 4, 0),
    (1, 1, 3, 3, 1, 2, 2, 1, 0, True,  4, 4, 0),
    (1, 1, 5, 5, 2, 3, 3, 1, 1, True,  4, 4, 0),
]


def _matrix_to_str(M, indent="  "):
    if M.size == 0:
        return indent + "(empty)"
    width = max(len(str(int(v))) for v in M.ravel())
    return "\n".join(
        indent + " ".join(f"{int(v):>{width}d}" for v in row) for row in M
    )


def _write_log(log_path, name, cfg_str, input_t, weight, bias, O_np, O_torch, O_sa):
    diff_np = O_sa.astype(np.int64) - O_np.astype(np.int64)
    diff_torch = O_sa.astype(np.int64) - O_torch.astype(np.int64)
    ok_np = bool(np.array_equal(O_sa, O_np))
    ok_torch = bool(np.array_equal(O_sa, O_torch))
    ok_npt = bool(np.array_equal(O_np, O_torch))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as f:
        f.write(f"=== {name} ===\n")
        f.write(f"dataflow: IS\n")
        f.write(f"config: {cfg_str}\n")
        f.write(
            f"shapes: input={input_t.shape}, weight={weight.shape}, "
            f"bias={bias.shape if bias is not None else None}, "
            f"output={O_np.shape}\n"
        )
        K = weight.shape[1] * weight.shape[2] * weight.shape[3]
        f.write(f"gemm K = C_in*kH*kW = {K}\n\n")
        f.write("--- bit-exact verdicts ---\n")
        f.write(f"SA(IS)  vs numpy   : {'PASS' if ok_np else 'FAIL'}\n")
        f.write(f"SA(IS)  vs PyTorch : {'PASS' if ok_torch else 'FAIL'}\n")
        f.write(f"numpy vs PyTorch (ref sanity): {'PASS' if ok_npt else 'FAIL'}\n")
        f.write(
            f"max|SA-numpy|   = {int(np.max(np.abs(diff_np)))}\n"
            f"max|SA-PyTorch| = {int(np.max(np.abs(diff_torch)))}\n\n"
        )

        H_out, W_out = O_np.shape[2], O_np.shape[3]
        if H_out <= 12 and W_out <= 12:
            f.write("\n--- output[batch=0, channel=0, :, :] ---\n")
            f.write("numpy:\n")
            f.write(_matrix_to_str(O_np[0, 0]) + "\n\n")
            f.write("PyTorch:\n")
            f.write(_matrix_to_str(O_torch[0, 0]) + "\n\n")
            f.write("SA(IS):\n")
            f.write(_matrix_to_str(O_sa[0, 0]) + "\n\n")
        else:
            f.write(f"\n--- output[0, 0, :8, :8] (truncated, full shape {O_np.shape[2:]}) ---\n")
            f.write("numpy:\n")
            f.write(_matrix_to_str(O_np[0, 0, :8, :8]) + "\n\n")
            f.write("SA(IS):\n")
            f.write(_matrix_to_str(O_sa[0, 0, :8, :8]) + "\n\n")
    return ok_np and ok_torch


@pytest.fixture(scope="session", autouse=True)
def _prepare_log_dir():
    if LOG_ROOT.exists():
        shutil.rmtree(LOG_ROOT)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "_summary.txt").write_text("Gate 4 (IS) - Conv2d via IS SA\n\n")
    yield


@pytest.mark.parametrize(
    "N,C_in,H_in,W_in,C_out,kH,kW,stride,pad,with_bias,R,C,seed",
    SCENARIOS,
    ids=lambda v: str(v),
)
def test_gate4_is_conv2d(
    N, C_in, H_in, W_in, C_out, kH, kW, stride, pad, with_bias, R, C, seed, tmp_path
):
    input_t = _stimulus_int8((N, C_in, H_in, W_in), seed=seed)
    weight = _stimulus_int8((C_out, C_in, kH, kW), seed=seed + 1000)
    bias = _stimulus_bias(C_out, seed=seed + 2000) if with_bias else None

    O_np = numpy_conv2d_reference(input_t, weight, bias, stride, pad)
    O_torch = pytorch_conv2d_reference(input_t, weight, bias, stride, pad)
    O_sa = conv2d_via_sa(
        input_t, weight, bias, stride, pad,
        pe_rows=R, pe_cols=C, work_dir=tmp_path,
        dataflow=IS,
    )

    cfg_str = (
        f"N={N} C_in={C_in} H={H_in} W={W_in} C_out={C_out} "
        f"k={kH}x{kW} stride={stride} pad={pad} bias={with_bias} PE={R}x{C} seed={seed}"
    )
    name = (
        f"conv_IS_N{N}_Cin{C_in}_H{H_in}xW{W_in}_Cout{C_out}_"
        f"k{kH}x{kW}_s{stride}_p{pad}_b{int(with_bias)}_PE{R}x{C}_seed{seed}"
    )
    log_path = LOG_ROOT / f"{name}.log"
    ok = _write_log(log_path, name, cfg_str, input_t, weight, bias, O_np, O_torch, O_sa)

    diff_np_max = int(np.max(np.abs(O_sa.astype(np.int64) - O_np.astype(np.int64))))
    diff_t_max = int(np.max(np.abs(O_sa.astype(np.int64) - O_torch.astype(np.int64))))
    line = (
        f"{name:90s}  max|SA-np|={diff_np_max:<6d} "
        f"max|SA-torch|={diff_t_max:<6d} {'PASS' if ok else 'FAIL'}"
    )
    with (LOG_ROOT / "_summary.txt").open("a") as f:
        f.write(line + "\n")
    print("\n" + line)

    if not np.array_equal(O_sa, O_np):
        idxs = np.argwhere(O_sa.astype(np.int64) - O_np.astype(np.int64) != 0)
        first = tuple(int(v) for v in idxs[0])
        pytest.fail(
            f"[{name}] SA(IS) vs numpy mismatch at {first}: "
            f"SA={int(O_sa[first])}, numpy={int(O_np[first])}\nSee {log_path}"
        )
    if not np.array_equal(O_sa, O_torch):
        idxs = np.argwhere(O_sa.astype(np.int64) - O_torch.astype(np.int64) != 0)
        first = tuple(int(v) for v in idxs[0])
        pytest.fail(
            f"[{name}] SA(IS) vs PyTorch mismatch at {first}: "
            f"SA={int(O_sa[first])}, PyTorch={int(O_torch[first])}\nSee {log_path}"
        )
