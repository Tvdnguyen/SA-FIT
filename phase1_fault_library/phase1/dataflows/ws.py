"""Weight-Stationary dataflow plugin + low-level single-tile helpers.

WS convention:
  - PE[r][c] holds B[r][c] (one weight per PE). Tile constraint: K = PE_ROWS,
    N = PE_COLS for the contracted sub-matrix.
  - Activation A streams LEFT-to-RIGHT across the array's rows, with row-skew
    (A[m, r] enters PE[r][0] at cycle m + r).
  - Partial sums stream TOP-to-BOTTOM along columns; the bottom row drains
    O[m, c] over time.
  - The streamed dimension is M (the input-row count). It is supplied as a
    runtime Verilog parameter M_TILE and chunked by `max_m_tile` if larger.

The plugin's `matmul()` handles all K/N/M tiling around this single-tile
primitive and uses ONE iverilog compile per call (reused across passes).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..memfile import (
    read_int32_matrix_decimal,
    write_int8_matrix_mem,
)
from ..sa_runner import (RTL_DIR, TB_DIR, compile_simulation, mul_sources, run_compiled,
                         run_simulation)
from .base import DataflowPlugin


# Backward-compat module-level exports (used by tests and conv2d/linear paths
# that pre-date the plugin refactor).
WS_RTL_SOURCES = [
    *mul_sources(),
    RTL_DIR / "pe" / "pe_ws.v",
    RTL_DIR / "sa" / "sa_ws.v",
]
WS_TB = TB_DIR / "tb_sa_ws.v"


def numpy_reference_single_tile(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Bit-exact INT32 reference for one WS tile (no quantization)."""
    if A.dtype != np.int8 or B.dtype != np.int8:
        raise TypeError(f"A, B must be int8; got {A.dtype}, {B.dtype}")
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2-D")
    if A.shape[1] != B.shape[0]:
        raise ValueError(
            f"shape mismatch: A.shape[1]={A.shape[1]} != B.shape[0]={B.shape[0]}"
        )
    return A.astype(np.int32) @ B.astype(np.int32)


def run_ws_single_tile(
    A: np.ndarray,
    B: np.ndarray,
    work_dir: Path,
    timeout_sec: float = 60.0,
) -> tuple[np.ndarray, str]:
    """Run the WS SA simulation for one tile (no Python-side tiling).

    Parameters
    ----------
    A : ndarray, int8, shape (M_TILE, PE_ROWS)
    B : ndarray, int8, shape (PE_ROWS, PE_COLS)
    work_dir : Path  -- where .mem files are written and the sim runs.

    Returns
    -------
    (O_sa, sim_stdout) where O_sa has shape (M_TILE, PE_COLS), dtype int32.
    """
    if A.dtype != np.int8 or B.dtype != np.int8:
        raise TypeError("A, B must be int8")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"A.shape[1]={A.shape[1]} != B.shape[0]={B.shape[0]}")
    M_TILE = A.shape[0]
    PE_ROWS = B.shape[0]
    PE_COLS = B.shape[1]

    work_dir.mkdir(parents=True, exist_ok=True)
    write_int8_matrix_mem(work_dir / "weights.mem", B)
    write_int8_matrix_mem(work_dir / "inputs.mem", A)

    sources = WS_RTL_SOURCES + [WS_TB]
    result = run_simulation(
        sources=sources,
        top_module="tb_sa_ws",
        work_dir=work_dir,
        parameters={"PE_ROWS": PE_ROWS, "PE_COLS": PE_COLS, "M_TILE": M_TILE},
        timeout_sec=timeout_sec,
    )

    O_sa = read_int32_matrix_decimal(work_dir / "output.txt", (M_TILE, PE_COLS))
    return O_sa, result.stdout


def _pad_int8(M: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    if M.dtype != np.int8:
        raise TypeError(f"expected int8, got {M.dtype}")
    if M.shape == target_shape:
        return M
    if M.shape[0] > target_shape[0] or M.shape[1] > target_shape[1]:
        raise ValueError(f"cannot pad {M.shape} to smaller shape {target_shape}")
    out = np.zeros(target_shape, dtype=np.int8)
    out[: M.shape[0], : M.shape[1]] = M
    return out


class WSDataflow(DataflowPlugin):
    """Weight-Stationary plugin."""

    @property
    def name(self) -> str:
        return "WS"

    @property
    def rtl_sources(self) -> list[Path]:
        return WS_RTL_SOURCES

    @property
    def tb_file(self) -> Path:
        return WS_TB

    @property
    def top_module(self) -> str:
        return "tb_sa_ws"

    def matmul(
        self,
        A: np.ndarray,
        B: np.ndarray,
        pe_rows: int,
        pe_cols: int,
        work_dir: Path,
        max_m_tile: int = 64,
        timeout_sec: float = 60.0,
        vcd_dir: Path | None = None,
        **_,
    ) -> np.ndarray:
        if A.dtype != np.int8 or B.dtype != np.int8:
            raise TypeError("A and B must be int8")
        if A.ndim != 2 or B.ndim != 2:
            raise ValueError("A and B must be 2-D")
        M, K = A.shape
        K_B, N = B.shape
        if K != K_B:
            raise ValueError(f"K mismatch: A K={K}, B K={K_B}")
        if M == 0 or K == 0 or N == 0:
            raise ValueError(f"degenerate shape: M={M}, K={K}, N={N}")

        K_pad = math.ceil(K / pe_rows) * pe_rows
        N_pad = math.ceil(N / pe_cols) * pe_cols

        A_padded = _pad_int8(A, (M, K_pad))
        B_padded = _pad_int8(B, (K_pad, N_pad))

        C_padded = np.zeros((M, N_pad), dtype=np.int32)

        m_chunk_size = min(M, max_m_tile)
        n_m_chunks = math.ceil(M / m_chunk_size)

        work_dir.mkdir(parents=True, exist_ok=True)
        if vcd_dir is not None:
            vcd_dir.mkdir(parents=True, exist_ok=True)
        compile_dir = work_dir / "_compile"
        sim_bin = compile_simulation(
            sources=self.rtl_sources + [self.tb_file],
            top_module=self.top_module,
            work_dir=compile_dir,
            parameters={"PE_ROWS": pe_rows, "PE_COLS": pe_cols, "M_TILE": m_chunk_size},
            timeout_sec=timeout_sec,
        )

        n_k_tiles = K_pad // pe_rows
        n_n_tiles = N_pad // pe_cols

        pass_idx = 0
        for m_chunk_idx in range(n_m_chunks):
            m_start = m_chunk_idx * m_chunk_size
            m_end = min(m_start + m_chunk_size, M)
            m_real = m_end - m_start
            A_m_chunk = np.zeros((m_chunk_size, K_pad), dtype=np.int8)
            A_m_chunk[:m_real] = A_padded[m_start:m_end]

            for k_tile in range(n_k_tiles):
                A_sub = A_m_chunk[:, k_tile * pe_rows : (k_tile + 1) * pe_rows]
                for n_tile in range(n_n_tiles):
                    B_sub = B_padded[
                        k_tile * pe_rows : (k_tile + 1) * pe_rows,
                        n_tile * pe_cols : (n_tile + 1) * pe_cols,
                    ]
                    pass_dir = work_dir / f"pass_m{m_chunk_idx}_k{k_tile}_n{n_tile}"
                    pass_dir.mkdir(parents=True, exist_ok=True)
                    write_int8_matrix_mem(pass_dir / "weights.mem", B_sub)
                    write_int8_matrix_mem(pass_dir / "inputs.mem", A_sub)
                    vcd_path = (vcd_dir / f"pass_{pass_idx:04d}.vcd") if vcd_dir else None
                    run_compiled(sim_bin, work_dir=pass_dir, timeout_sec=timeout_sec,
                                 vcd_path=vcd_path)
                    O_partial = read_int32_matrix_decimal(
                        pass_dir / "output.txt", (m_chunk_size, pe_cols)
                    )
                    C_padded[
                        m_start:m_end,
                        n_tile * pe_cols : (n_tile + 1) * pe_cols,
                    ] += O_partial[:m_real]
                    pass_idx += 1

        return C_padded[:, :N]


# Singleton instance — import this from `dataflows`.
WS = WSDataflow()
