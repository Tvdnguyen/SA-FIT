"""Gate 3 - WS tiled GEMM, bit-exact vs numpy for matrices > PE array.

Sweeps include:
  - Shapes that ARE multiples of PE array (clean tiling, no padding).
  - K and/or N not multiples (zero-pad triggered).
  - Asymmetric PE geometry (R != C).
  - Larger PE (8x8) to validate parameterization.
  - Tiny edge cases (M=1, K=1, N=1).

Each scenario produces a persistent log under runs/gate3/.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from phase1.constants import INT8_MAX, INT8_MIN
from phase1.gemm import ws_matmul


PHASE1_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = PHASE1_ROOT / "runs" / "gate3"


def _stimulus(shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.integers(low=INT8_MIN, high=INT8_MAX + 1, size=shape, dtype=np.int32)
    # Re-roll zeros: keep non-zero stimulus so a multiplier short-to-zero would
    # surface (legacy pitfall 2). Padding zeros are added by the dispatcher
    # itself and are intentional.
    while np.any(x == 0):
        mask = x == 0
        x = np.where(
            mask,
            rng.integers(low=INT8_MIN, high=INT8_MAX + 1, size=shape, dtype=np.int32),
            x,
        )
    return x.astype(np.int8)


# (M, K, N, PE_ROWS, PE_COLS, seed)
SCENARIOS = [
    # --- Sanity: single tile (matches Gate 2). ---
    (4, 4, 4, 4, 4, 0),

    # --- K is a multiple of PE_ROWS (no K-pad), N is a multiple of PE_COLS. ---
    (4, 8, 4, 4, 4, 0),
    (4, 8, 4, 4, 4, 1),
    (4, 8, 8, 4, 4, 0),
    (8, 8, 8, 4, 4, 0),
    (8, 8, 8, 4, 4, 1),
    (16, 16, 16, 4, 4, 0),

    # --- K not a multiple of PE_ROWS (zero-pad K). ---
    (4, 5, 4, 4, 4, 0),
    (4, 7, 4, 4, 4, 0),
    (4, 9, 4, 4, 4, 0),

    # --- N not a multiple of PE_COLS (zero-pad N). ---
    (4, 4, 5, 4, 4, 0),
    (4, 4, 7, 4, 4, 0),
    (4, 4, 9, 4, 4, 0),

    # --- Both K and N have tails. ---
    (5, 5, 5, 4, 4, 0),
    (5, 5, 5, 4, 4, 1),
    (7, 11, 13, 4, 4, 0),
    (3, 13, 5, 4, 4, 0),

    # --- Asymmetric PE shapes (R != C). ---
    (4, 4, 8, 4, 8, 0),
    (4, 8, 4, 8, 4, 0),
    (8, 8, 8, 4, 8, 0),
    (8, 8, 8, 8, 4, 0),
    (6, 10, 12, 4, 8, 0),

    # --- Larger PE arrays. ---
    (8, 8, 8, 8, 8, 0),
    (8, 8, 8, 8, 8, 1),
    (16, 16, 16, 8, 8, 0),
    (7, 11, 13, 8, 8, 0),

    # --- Tiny edges. ---
    (1, 1, 1, 4, 4, 0),
    (1, 1, 1, 4, 4, 1),
    (1, 4, 1, 4, 4, 0),
    (4, 1, 4, 4, 4, 0),
    (1, 1, 1, 8, 8, 0),
]


def _matrix_to_str(M: np.ndarray, indent: str = "  ") -> str:
    if M.size == 0:
        return indent + "(empty)"
    width = max(len(str(int(v))) for v in M.ravel())
    return "\n".join(
        indent + " ".join(f"{int(v):>{width}d}" for v in row) for row in M
    )


def _write_log(
    log_path: Path,
    name: str,
    A: np.ndarray,
    B: np.ndarray,
    O_ref: np.ndarray,
    O_sa: np.ndarray,
    pe_rows: int,
    pe_cols: int,
    show_full_threshold: int = 12,
) -> bool:
    diff = O_sa.astype(np.int64) - O_ref.astype(np.int64)
    ok = bool(np.array_equal(O_sa, O_ref))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as f:
        f.write(f"=== {name} ===\n")
        f.write(
            f"A.shape={A.shape} (M x K), B.shape={B.shape} (K x N), "
            f"O.shape={O_ref.shape} (M x N), PE={pe_rows}x{pe_cols}\n"
        )
        import math
        K_pad = math.ceil(A.shape[1] / pe_rows) * pe_rows
        N_pad = math.ceil(B.shape[1] / pe_cols) * pe_cols
        f.write(
            f"tiling: K_pad={K_pad} ({K_pad // pe_rows} K-tiles), "
            f"N_pad={N_pad} ({N_pad // pe_cols} N-tiles), "
            f"total {(K_pad // pe_rows) * (N_pad // pe_cols)} SA passes\n"
        )
        f.write("operands INT8 (signed), accumulator/output INT32 (signed)\n\n")

        max_dim = max(A.shape + B.shape + O_ref.shape)
        full = max_dim <= show_full_threshold
        if full:
            f.write("A (inputs, INT8):\n")
            f.write(_matrix_to_str(A) + "\n\n")
            f.write("B (weights, INT8):\n")
            f.write(_matrix_to_str(B) + "\n\n")
            f.write("Reference O = numpy.matmul(A.int32, B.int32):\n")
            f.write(_matrix_to_str(O_ref) + "\n\n")
            f.write("SA output O (tiled WS sim):\n")
            f.write(_matrix_to_str(O_sa) + "\n\n")
            f.write("Diff (SA - reference):\n")
            f.write(_matrix_to_str(diff.astype(np.int32)) + "\n\n")
        else:
            f.write(f"(matrices large; showing first 4 rows of each)\n\n")
            f.write("A[:4]:\n");      f.write(_matrix_to_str(A[:4]) + "\n\n")
            f.write("B[:4]:\n");      f.write(_matrix_to_str(B[:4]) + "\n\n")
            f.write("Ref O[:4]:\n");  f.write(_matrix_to_str(O_ref[:4]) + "\n\n")
            f.write("SA  O[:4]:\n");  f.write(_matrix_to_str(O_sa[:4]) + "\n\n")
            f.write("Diff[:4]:\n");   f.write(
                _matrix_to_str(diff[:4].astype(np.int32)) + "\n\n"
            )

        if ok:
            f.write("VERDICT: PASS  (bit-exact match)\n")
        else:
            idxs = np.argwhere(diff != 0)
            first = tuple(int(v) for v in idxs[0])
            f.write(
                f"VERDICT: FAIL  first divergence at {first}: "
                f"SA={int(O_sa[first])}  ref={int(O_ref[first])}  "
                f"diff={int(diff[first])}\n"
            )
    return ok


@pytest.fixture(scope="session", autouse=True)
def _prepare_log_dir():
    if LOG_ROOT.exists():
        shutil.rmtree(LOG_ROOT)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "_summary.txt").write_text("Gate 3 - WS tiled GEMM\n\n")
    yield


@pytest.mark.parametrize("M,K,N,R,C,seed", SCENARIOS, ids=lambda v: str(v))
def test_gate3_ws_tiled_gemm(M, K, N, R, C, seed, tmp_path):
    A = _stimulus((M, K), seed=seed)
    B = _stimulus((K, N), seed=seed + 1000)

    O_ref = A.astype(np.int32) @ B.astype(np.int32)
    O_sa = ws_matmul(A, B, pe_rows=R, pe_cols=C, work_dir=tmp_path)

    name = f"M{M}_K{K}_N{N}_PE{R}x{C}_seed{seed}"
    log_path = LOG_ROOT / f"{name}.log"
    ok = _write_log(log_path, name, A, B, O_ref, O_sa, pe_rows=R, pe_cols=C)

    diff_max = int(np.max(np.abs(O_sa.astype(np.int64) - O_ref.astype(np.int64))))
    line = f"{name:42s} max|diff|={diff_max:<8d} {'PASS' if ok else 'FAIL'}"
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
