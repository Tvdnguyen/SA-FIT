"""Gate 2 (IS dataflow) - IS systolic array, single-tile GEMM bit-exact vs numpy.

Mirrors test_gate2_sa_single_tile.py (WS) but exercises `run_is_single_tile`
directly (no Python-side tiling). The IS tile constraint is A.shape ==
(PE_ROWS, PE_COLS) preloaded; B is (PE_COLS, N_TILE) streamed. For Gate 2 we
fix M = K = N = 4 on a 4x4 PE array (single SA pass).

Sweeps 5 stimulus distributions x 5 random seeds = 25 scenarios. Persistent
logs under runs/gate2_is/.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from phase1.constants import INT8_MAX, INT8_MIN
from phase1.dataflows.input_stationary import (
    numpy_reference_single_tile,
    run_is_single_tile,
)


PHASE1_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = PHASE1_ROOT / "runs" / "gate2_is"

PE_ROWS = 4
PE_COLS = 4
N_TILE = 4

STIM_TYPES = ["random", "all_pos", "all_neg", "near_max", "small_mag"]
SEEDS = [0, 1, 2, 3, 4]


def _stimulus(stim_type: str, shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if stim_type == "random":
        x = rng.integers(low=INT8_MIN, high=INT8_MAX + 1, size=shape, dtype=np.int32)
        while np.any(x == 0):
            mask = x == 0
            x = np.where(
                mask,
                rng.integers(low=INT8_MIN, high=INT8_MAX + 1, size=shape, dtype=np.int32),
                x,
            )
    elif stim_type == "all_pos":
        x = rng.integers(low=1, high=INT8_MAX + 1, size=shape, dtype=np.int32)
    elif stim_type == "all_neg":
        x = rng.integers(low=INT8_MIN, high=0, size=shape, dtype=np.int32)
    elif stim_type == "near_max":
        sgn = rng.integers(low=0, high=2, size=shape, dtype=np.int32) * 2 - 1
        mag = rng.integers(low=120, high=INT8_MAX + 1, size=shape, dtype=np.int32)
        x = np.clip(sgn * mag, INT8_MIN, INT8_MAX)
        while np.any(x == 0):
            mask = x == 0
            x = np.where(mask, INT8_MAX, x)
    elif stim_type == "small_mag":
        sgn = rng.integers(low=0, high=2, size=shape, dtype=np.int32) * 2 - 1
        mag = rng.integers(low=1, high=6, size=shape, dtype=np.int32)
        x = sgn * mag
    else:
        raise ValueError(f"unknown stim_type: {stim_type}")
    return x.astype(np.int8)


def _matrix_to_str(M: np.ndarray, indent: str = "  ") -> str:
    if M.size == 0:
        return indent + "(empty)"
    width = max(len(str(int(v))) for v in M.ravel())
    return "\n".join(
        indent + " ".join(f"{int(v):>{width}d}" for v in row) for row in M
    )


def _write_comparison_log(
    log_path: Path,
    name: str,
    A: np.ndarray,
    B: np.ndarray,
    O_ref: np.ndarray,
    O_sa: np.ndarray,
    sim_stdout: str,
) -> bool:
    diff = O_sa.astype(np.int64) - O_ref.astype(np.int64)
    ok = bool(np.array_equal(O_sa, O_ref))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as f:
        f.write(f"=== {name} ===\n")
        f.write(
            f"shapes: A={A.shape} (PE_ROWS x PE_COLS, preloaded), "
            f"B={B.shape} (PE_COLS x N_TILE, streamed), "
            f"O={O_ref.shape} (PE_ROWS x N_TILE)\n"
        )
        f.write("operands INT8 (signed), accumulator/output INT32 (signed)\n\n")
        f.write("A (inputs, INT8, preloaded into PEs):\n")
        f.write(_matrix_to_str(A) + "\n\n")
        f.write("B (weights, INT8, streamed):\n")
        f.write(_matrix_to_str(B) + "\n\n")
        f.write("Reference O = numpy.matmul(A.astype(int32), B.astype(int32)):\n")
        f.write(_matrix_to_str(O_ref) + "\n\n")
        f.write("SA output O (Icarus Verilog simulation of sa_is):\n")
        f.write(_matrix_to_str(O_sa) + "\n\n")
        f.write("Diff (SA - reference):\n")
        f.write(_matrix_to_str(diff.astype(np.int32)) + "\n\n")
        if ok:
            f.write("VERDICT: PASS  (bit-exact match)\n")
        else:
            idxs = np.argwhere(diff != 0)
            first = tuple(int(v) for v in idxs[0])
            f.write(
                f"VERDICT: FAIL  first divergence at index {first}: "
                f"SA={int(O_sa[first])}  ref={int(O_ref[first])}  "
                f"diff={int(diff[first])}\n"
            )
        f.write("\n--- iverilog stdout ---\n")
        f.write(sim_stdout)
    return ok


@pytest.fixture(scope="session", autouse=True)
def _prepare_log_dir():
    if LOG_ROOT.exists():
        shutil.rmtree(LOG_ROOT)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "_summary.txt").write_text("Gate 2 (IS) - IS single-tile GEMM\n\n")
    yield


SCENARIOS = [(stim, seed) for stim in STIM_TYPES for seed in SEEDS]


@pytest.mark.parametrize("stim_type,seed", SCENARIOS, ids=lambda v: str(v))
def test_gate2_is_single_tile(stim_type, seed, tmp_path):
    A = _stimulus(stim_type, (PE_ROWS, PE_COLS), seed)
    B = _stimulus(stim_type, (PE_COLS, N_TILE), seed + 1000)

    O_ref = numpy_reference_single_tile(A, B)
    O_sa, sim_stdout = run_is_single_tile(A, B, work_dir=tmp_path)

    name = f"is_{PE_ROWS}x{PE_COLS}_{stim_type}_seed{seed}"
    log_path = LOG_ROOT / f"{name}.log"
    ok = _write_comparison_log(log_path, name, A, B, O_ref, O_sa, sim_stdout)

    diff_max = int(np.max(np.abs(O_sa.astype(np.int64) - O_ref.astype(np.int64))))
    line = f"{name:38s} max|diff|={diff_max:<6d} {'PASS' if ok else 'FAIL'}"
    with (LOG_ROOT / "_summary.txt").open("a") as f:
        f.write(line + "\n")
    print("\n" + line)

    if not ok:
        idxs = np.argwhere(O_sa.astype(np.int64) - O_ref.astype(np.int64) != 0)
        first = tuple(int(v) for v in idxs[0])
        pytest.fail(
            f"[{name}] SA mismatch at {first}: "
            f"SA={int(O_sa[first])}, ref={int(O_ref[first])}\n"
            f"See {log_path}"
        )
