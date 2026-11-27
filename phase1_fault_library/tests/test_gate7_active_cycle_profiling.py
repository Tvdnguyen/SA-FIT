"""Gate 7 (Algorithm 1) - Active Cycle Profiling on the three dataflows.

Verifies that the VCD-based profiler:

  1. Produces a bit-exact matmul output (the +VCD plusarg must not change RTL
     behavior).
  2. Counts exactly `M_real * N_real * K_real` active MACs across all PEs and
     all tile passes (i.e. tile padding and the dataflow's setup cycles are
     correctly excluded).
  3. Covers every PE in the array when the GEMM shape is at least the array
     size on all three dimensions.

Per-scenario logs are written under `runs/gate7/`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from phase1.constants import INT8_MAX, INT8_MIN
from phase1.dataflows import IS, OS, WS
from phase1.profiling.active_cycles import profile_matmul


PHASE1_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = PHASE1_ROOT / "runs" / "gate7"


def _stimulus(shape: tuple[int, int], seed: int) -> np.ndarray:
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
    # (dataflow, M, K, N, PE_ROWS, PE_COLS, seed)
    (WS, 4, 4, 4, 4, 4, 0),
    (IS, 4, 4, 4, 4, 4, 0),
    (OS, 4, 4, 4, 4, 4, 0),

    (WS, 8, 8, 8, 4, 4, 0),
    (IS, 8, 8, 8, 4, 4, 0),
    (OS, 8, 8, 8, 4, 4, 0),

    # Non-divisible shapes — exercise the tile-padding zero-exclusion path.
    (WS, 5, 5, 5, 4, 4, 0),
    (IS, 5, 5, 5, 4, 4, 0),
    (OS, 5, 5, 5, 4, 4, 0),

    (WS, 7, 11, 13, 4, 4, 0),
    (IS, 7, 11, 13, 4, 4, 0),
    (OS, 7, 11, 13, 4, 4, 0),

    # Rectangular PE arrays.
    (WS, 8, 8, 8, 4, 8, 0),
    (IS, 8, 8, 8, 4, 8, 0),
    (OS, 8, 8, 8, 4, 8, 0),

    (WS, 8, 8, 8, 8, 8, 0),
    (IS, 8, 8, 8, 8, 8, 0),
    (OS, 8, 8, 8, 8, 8, 0),
]


def _write_log(log_path, name, df, M, K, N, R, C, tmap, total_macs, expected_macs, ok):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as f:
        f.write(f"=== {name} ===\n")
        f.write(f"dataflow={df.name}  shape=(M={M}, K={K}, N={N})  PE={R}x{C}\n")
        f.write(f"n_passes        = {tmap.meta.get('n_passes')}\n")
        f.write(f"total_cycles    = {tmap.meta.get('total_cycles')}\n")
        f.write(f"total_active    = {total_macs}\n")
        f.write(f"expected_active = {expected_macs} (= M*K*N)\n")
        f.write(f"density (active / total cycles / PE) = "
                f"{tmap.density(tmap.meta.get('total_cycles', 1)):.2%}\n\n")
        f.write("Active count per PE:\n")
        for r in range(R):
            row_vals = [tmap.count(r, c) for c in range(C)]
            f.write("  " + "  ".join(f"PE({r},{c}):{v:4d}" for c, v in enumerate(row_vals)) + "\n")
        f.write(f"\nVERDICT: {'PASS' if ok else 'FAIL'}\n")


@pytest.fixture(scope="session", autouse=True)
def _prepare_log_dir():
    if LOG_ROOT.exists():
        shutil.rmtree(LOG_ROOT)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "_summary.txt").write_text(
        "Gate 7 - Active Cycle Profiling (Algorithm 1)\n\n"
    )
    yield


@pytest.mark.parametrize(
    "dataflow,M,K,N,R,C,seed",
    SCENARIOS,
    ids=[
        f"{s[0].name}_M{s[1]}_K{s[2]}_N{s[3]}_PE{s[4]}x{s[5]}_seed{s[6]}"
        for s in SCENARIOS
    ],
)
def test_gate7_active_cycle_profiling(dataflow, M, K, N, R, C, seed, tmp_path):
    A = _stimulus((M, K), seed=seed)
    B = _stimulus((K, N), seed=seed + 1000)

    C_sa, tmap = profile_matmul(
        A, B, dataflow=dataflow, pe_rows=R, pe_cols=C, work_dir=tmp_path,
        meta={"M": M, "K": K, "N": N, "PE_ROWS": R, "PE_COLS": C, "seed": seed},
    )

    # Invariant 1: matmul still bit-exact (VCD probe must be a pure side-effect).
    ref = A.astype(np.int32) @ B.astype(np.int32)
    matmul_ok = bool(np.array_equal(C_sa, ref))

    # Invariant 2: total active MACs == M*N*K.
    total_macs = tmap.total_active()
    expected_macs = M * N * K
    count_ok = total_macs == expected_macs

    # Invariant 3: every PE used when the GEMM is at least array-sized.
    if M >= R and N >= C and K >= max(R, C):
        all_pes_used = all(tmap.count(r, c) > 0 for r in range(R) for c in range(C))
    else:
        all_pes_used = True   # too small to require full coverage

    ok = matmul_ok and count_ok and all_pes_used

    name = (
        f"{dataflow.name}_M{M}_K{K}_N{N}_PE{R}x{C}_seed{seed}"
    )
    log_path = LOG_ROOT / f"{name}.log"
    _write_log(log_path, name, dataflow, M, K, N, R, C, tmap, total_macs, expected_macs, ok)

    summary_line = (
        f"{name:42s}  matmul={'OK' if matmul_ok else 'FAIL'}  "
        f"active={total_macs:6d}/{expected_macs:<6d}  "
        f"coverage={'full' if all_pes_used else 'partial'}  "
        f"{'PASS' if ok else 'FAIL'}"
    )
    with (LOG_ROOT / "_summary.txt").open("a") as f:
        f.write(summary_line + "\n")
    print("\n" + summary_line)

    # JSON serialization round-trip — proves the on-disk schema is stable.
    json_path = LOG_ROOT / f"{name}.json"
    tmap.to_json(json_path)
    from phase1.profiling.tmap import TMap
    tmap_back = TMap.from_json(json_path)
    assert tmap_back.dataflow == tmap.dataflow
    assert tmap_back.pe_rows == tmap.pe_rows
    assert tmap_back.pe_cols == tmap.pe_cols
    assert tmap_back.active == tmap.active

    if not matmul_ok:
        pytest.fail(f"[{name}] matmul vs numpy mismatch (VCD probe broke RTL?)\nSee {log_path}")
    if not count_ok:
        pytest.fail(
            f"[{name}] total_active={total_macs} != expected M*N*K={expected_macs}\n"
            f"Per-PE counts:\n"
            + "\n".join(
                "  " + "  ".join(f"PE({r},{c}):{tmap.count(r, c):3d}" for c in range(C))
                for r in range(R)
            )
            + f"\nSee {log_path}"
        )
    if not all_pes_used:
        pytest.fail(f"[{name}] some PE never active despite shape ≥ array. See {log_path}")
