"""Output-Stationary dataflow plugin.

OS convention:
  - PE[r][c] accumulates one element of C[r][c] locally over K cycles. Tile
    constraint pins M = PE_ROWS, N = PE_COLS for the matrix sub-block.
  - Activation A streams LEFT-to-RIGHT along rows with row-skew:
    A[r, k] enters PE[r][0] at cycle k + r.
  - Weight B streams TOP-to-BOTTOM along columns with column-skew:
    B[k, c] enters PE[0][c] at cycle k + c.
  - A[r,k] and B[k,c] meet at PE[r][c] at cycle k + r + c -- the MAC site.
  - The streamed dimension is K (the contraction depth). It is chunked by
    `max_k_tile` if K is large; partial sums across K-chunks are accumulated
    in Python.

Compared to WS / IS: in OS BOTH operands stream and the *output* stays put.
The plugin's Python tiling iterates over M-tiles, N-tiles, and K-chunks; one
SA pass produces one (PE_ROWS, PE_COLS) partial result tile that is added to
the output accumulator for that (M-tile, N-tile) cell.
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


OS_RTL_SOURCES = [
    *mul_sources(),
    RTL_DIR / "pe" / "pe_os.v",
    RTL_DIR / "sa" / "sa_os.v",
]
OS_TB = TB_DIR / "tb_sa_os.v"


def numpy_reference_single_tile(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Bit-exact INT32 reference for one OS tile (no quantization)."""
    if A.dtype != np.int8 or B.dtype != np.int8:
        raise TypeError(f"A, B must be int8; got {A.dtype}, {B.dtype}")
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2-D")
    if A.shape[1] != B.shape[0]:
        raise ValueError(
            f"shape mismatch: A.shape[1]={A.shape[1]} != B.shape[0]={B.shape[0]}"
        )
    return A.astype(np.int32) @ B.astype(np.int32)


def run_os_single_tile(
    A: np.ndarray,
    B: np.ndarray,
    work_dir: Path,
    timeout_sec: float = 60.0,
) -> tuple[np.ndarray, str]:
    """Run the OS SA simulation for one tile (no Python-side tiling).

    Parameters
    ----------
    A : ndarray int8, shape (PE_ROWS, K_TILE) -- streamed left->right.
    B : ndarray int8, shape (K_TILE, PE_COLS) -- streamed top->down.
    work_dir : Path -- where .mem files are written and the sim runs.

    Returns
    -------
    (O_sa, sim_stdout) where O_sa has shape (PE_ROWS, PE_COLS), dtype int32.
    """
    if A.dtype != np.int8 or B.dtype != np.int8:
        raise TypeError("A, B must be int8")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"A.shape[1]={A.shape[1]} != B.shape[0]={B.shape[0]}")
    PE_ROWS = A.shape[0]
    K_TILE = A.shape[1]
    PE_COLS = B.shape[1]

    work_dir.mkdir(parents=True, exist_ok=True)
    write_int8_matrix_mem(work_dir / "inputs.mem", A)
    write_int8_matrix_mem(work_dir / "weights.mem", B)

    sources = OS_RTL_SOURCES + [OS_TB]
    result = run_simulation(
        sources=sources,
        top_module="tb_sa_os",
        work_dir=work_dir,
        parameters={"PE_ROWS": PE_ROWS, "PE_COLS": PE_COLS, "K_TILE": K_TILE},
        timeout_sec=timeout_sec,
    )

    O_sa = read_int32_matrix_decimal(work_dir / "output.txt", (PE_ROWS, PE_COLS))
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


class OSDataflow(DataflowPlugin):
    """Output-Stationary plugin."""

    @property
    def name(self) -> str:
        return "OS"

    @property
    def rtl_sources(self) -> list[Path]:
        return OS_RTL_SOURCES

    @property
    def tb_file(self) -> Path:
        return OS_TB

    @property
    def top_module(self) -> str:
        return "tb_sa_os"

    def matmul(
        self,
        A: np.ndarray,
        B: np.ndarray,
        pe_rows: int,
        pe_cols: int,
        work_dir: Path,
        max_k_tile: int = 64,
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

        # OS tile constraint: M-tile = PE_ROWS, N-tile = PE_COLS.
        M_pad = math.ceil(M / pe_rows) * pe_rows
        N_pad = math.ceil(N / pe_cols) * pe_cols

        A_padded = _pad_int8(A, (M_pad, K))
        B_padded = _pad_int8(B, (K, N_pad))

        C_padded = np.zeros((M_pad, N_pad), dtype=np.int32)

        # K is the streamed dim; chunk so the iverilog binary's K_TILE stays bounded.
        k_chunk_size = min(K, max_k_tile)
        n_k_chunks = math.ceil(K / k_chunk_size)

        work_dir.mkdir(parents=True, exist_ok=True)
        if vcd_dir is not None:
            vcd_dir.mkdir(parents=True, exist_ok=True)
        compile_dir = work_dir / "_compile"
        sim_bin = compile_simulation(
            sources=self.rtl_sources + [self.tb_file],
            top_module=self.top_module,
            work_dir=compile_dir,
            parameters={"PE_ROWS": pe_rows, "PE_COLS": pe_cols, "K_TILE": k_chunk_size},
            timeout_sec=timeout_sec,
        )

        n_m_tiles = M_pad // pe_rows
        n_n_tiles = N_pad // pe_cols

        pass_idx = 0
        for m_tile in range(n_m_tiles):
            for n_tile in range(n_n_tiles):
                for k_chunk_idx in range(n_k_chunks):
                    k_start = k_chunk_idx * k_chunk_size
                    k_end = min(k_start + k_chunk_size, K)
                    k_real = k_end - k_start

                    A_sub = np.zeros((pe_rows, k_chunk_size), dtype=np.int8)
                    A_sub[:, :k_real] = A_padded[
                        m_tile * pe_rows : (m_tile + 1) * pe_rows,
                        k_start:k_end,
                    ]

                    B_sub = np.zeros((k_chunk_size, pe_cols), dtype=np.int8)
                    B_sub[:k_real, :] = B_padded[
                        k_start:k_end,
                        n_tile * pe_cols : (n_tile + 1) * pe_cols,
                    ]

                    pass_dir = work_dir / f"pass_m{m_tile}_n{n_tile}_k{k_chunk_idx}"
                    pass_dir.mkdir(parents=True, exist_ok=True)
                    write_int8_matrix_mem(pass_dir / "inputs.mem",  A_sub)
                    write_int8_matrix_mem(pass_dir / "weights.mem", B_sub)
                    vcd_path = (vcd_dir / f"pass_{pass_idx:04d}.vcd") if vcd_dir else None
                    run_compiled(sim_bin, work_dir=pass_dir, timeout_sec=timeout_sec,
                                 vcd_path=vcd_path)
                    O_partial = read_int32_matrix_decimal(
                        pass_dir / "output.txt", (pe_rows, pe_cols)
                    )
                    C_padded[
                        m_tile * pe_rows : (m_tile + 1) * pe_rows,
                        n_tile * pe_cols : (n_tile + 1) * pe_cols,
                    ] += O_partial
                    pass_idx += 1

        return C_padded[:M, :N]


# Singleton instance.
OS = OSDataflow()
