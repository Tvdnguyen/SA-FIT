"""Input-Stationary dataflow plugin.

IS convention:
  - PE[r][c] holds A[r][c] (one activation per PE). Tile constraint:
    M = PE_ROWS, K = PE_COLS for the matrix sub-block.
  - Weight B streams TOP-to-BOTTOM along columns with column-skew:
    B[c, j] enters PE[0][c] at cycle j + c.
  - Partial sums stream LEFT-to-RIGHT along rows; the rightmost PE in each
    row drains O[r, j] over time.
  - The streamed dimension is N (the output-column count). It is supplied as
    a runtime Verilog parameter N_TILE and chunked by `max_n_tile` if larger.

Compared to WS: the roles of (preloaded, streamed) operands are swapped, and
the tile constraint moves from (K = PE_ROWS) to (M = PE_ROWS, K = PE_COLS).
The Python tiling loop iterates over M-tiles and K-tiles (with K being the
contraction dim, partial sums accumulated externally across K-tiles).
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


IS_RTL_SOURCES = [
    *mul_sources(),
    RTL_DIR / "pe" / "pe_is.v",
    RTL_DIR / "sa" / "sa_is.v",
]
IS_TB = TB_DIR / "tb_sa_is.v"


def numpy_reference_single_tile(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Bit-exact INT32 reference for one IS tile (no quantization)."""
    if A.dtype != np.int8 or B.dtype != np.int8:
        raise TypeError(f"A, B must be int8; got {A.dtype}, {B.dtype}")
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2-D")
    if A.shape[1] != B.shape[0]:
        raise ValueError(
            f"shape mismatch: A.shape[1]={A.shape[1]} != B.shape[0]={B.shape[0]}"
        )
    return A.astype(np.int32) @ B.astype(np.int32)


def run_is_single_tile(
    A: np.ndarray,
    B: np.ndarray,
    work_dir: Path,
    timeout_sec: float = 60.0,
) -> tuple[np.ndarray, str]:
    """Run the IS SA simulation for one tile (no Python-side tiling).

    Parameters
    ----------
    A : ndarray, int8, shape (PE_ROWS, PE_COLS)   -- preloaded into PEs
    B : ndarray, int8, shape (PE_COLS, N_TILE)    -- streamed top->down
    work_dir : Path  -- where .mem files are written and the sim runs.

    Returns
    -------
    (O_sa, sim_stdout) where O_sa has shape (PE_ROWS, N_TILE), dtype int32.
    """
    if A.dtype != np.int8 or B.dtype != np.int8:
        raise TypeError("A, B must be int8")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"A.shape[1]={A.shape[1]} != B.shape[0]={B.shape[0]}")
    PE_ROWS = A.shape[0]
    PE_COLS = A.shape[1]
    N_TILE = B.shape[1]

    work_dir.mkdir(parents=True, exist_ok=True)
    write_int8_matrix_mem(work_dir / "inputs.mem", A)
    write_int8_matrix_mem(work_dir / "weights.mem", B)

    sources = IS_RTL_SOURCES + [IS_TB]
    result = run_simulation(
        sources=sources,
        top_module="tb_sa_is",
        work_dir=work_dir,
        parameters={"PE_ROWS": PE_ROWS, "PE_COLS": PE_COLS, "N_TILE": N_TILE},
        timeout_sec=timeout_sec,
    )

    O_sa = read_int32_matrix_decimal(work_dir / "output.txt", (PE_ROWS, N_TILE))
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


class ISDataflow(DataflowPlugin):
    """Input-Stationary plugin."""

    @property
    def name(self) -> str:
        return "IS"

    @property
    def rtl_sources(self) -> list[Path]:
        return IS_RTL_SOURCES

    @property
    def tb_file(self) -> Path:
        return IS_TB

    @property
    def top_module(self) -> str:
        return "tb_sa_is"

    def matmul(
        self,
        A: np.ndarray,
        B: np.ndarray,
        pe_rows: int,
        pe_cols: int,
        work_dir: Path,
        max_n_tile: int = 64,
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

        # IS tile constraint: M-tile = PE_ROWS, K-tile = PE_COLS.
        M_pad = math.ceil(M / pe_rows) * pe_rows
        K_pad = math.ceil(K / pe_cols) * pe_cols

        A_padded = _pad_int8(A, (M_pad, K_pad))
        B_padded = _pad_int8(B, (K_pad, N))

        C_padded = np.zeros((M_pad, N), dtype=np.int32)

        # N is the streamed dim; we chunk it so the iverilog binary's N_TILE
        # parameter stays bounded.
        n_chunk_size = min(N, max_n_tile)
        n_n_chunks = math.ceil(N / n_chunk_size)

        work_dir.mkdir(parents=True, exist_ok=True)
        if vcd_dir is not None:
            vcd_dir.mkdir(parents=True, exist_ok=True)
        compile_dir = work_dir / "_compile"
        sim_bin = compile_simulation(
            sources=self.rtl_sources + [self.tb_file],
            top_module=self.top_module,
            work_dir=compile_dir,
            parameters={"PE_ROWS": pe_rows, "PE_COLS": pe_cols, "N_TILE": n_chunk_size},
            timeout_sec=timeout_sec,
        )

        n_m_tiles = M_pad // pe_rows
        n_k_tiles = K_pad // pe_cols

        pass_idx = 0
        for n_chunk_idx in range(n_n_chunks):
            n_start = n_chunk_idx * n_chunk_size
            n_end = min(n_start + n_chunk_size, N)
            n_real = n_end - n_start
            # Pad N to n_chunk_size on the tail so M_TILE-like param matches binary.
            B_n_chunk = np.zeros((K_pad, n_chunk_size), dtype=np.int8)
            B_n_chunk[:, :n_real] = B_padded[:, n_start:n_end]

            for m_tile in range(n_m_tiles):
                for k_tile in range(n_k_tiles):
                    A_sub = A_padded[
                        m_tile * pe_rows : (m_tile + 1) * pe_rows,
                        k_tile * pe_cols : (k_tile + 1) * pe_cols,
                    ]
                    B_sub = B_n_chunk[
                        k_tile * pe_cols : (k_tile + 1) * pe_cols,
                        :,
                    ]
                    pass_dir = work_dir / f"pass_n{n_chunk_idx}_m{m_tile}_k{k_tile}"
                    pass_dir.mkdir(parents=True, exist_ok=True)
                    write_int8_matrix_mem(pass_dir / "inputs.mem",  A_sub)
                    write_int8_matrix_mem(pass_dir / "weights.mem", B_sub)
                    vcd_path = (vcd_dir / f"pass_{pass_idx:04d}.vcd") if vcd_dir else None
                    run_compiled(sim_bin, work_dir=pass_dir, timeout_sec=timeout_sec,
                                 vcd_path=vcd_path)
                    O_partial = read_int32_matrix_decimal(
                        pass_dir / "output.txt", (pe_rows, n_chunk_size)
                    )
                    C_padded[
                        m_tile * pe_rows : (m_tile + 1) * pe_rows,
                        n_start:n_end,
                    ] += O_partial[:, :n_real]
                    pass_idx += 1

        return C_padded[:M, :]


# Singleton instance.
IS = ISDataflow()
