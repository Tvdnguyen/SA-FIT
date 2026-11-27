"""Dataflow-agnostic GEMM entry point.

This module owns nothing except a thin dispatcher that hands `(A, B)` to a
`DataflowPlugin.matmul()`. All dataflow-specific tile-iteration, mem-file
layout, and iverilog driving live inside the plugin (see `dataflows/ws.py`,
later `dataflows/input_stationary.py`, `dataflows/output_stationary.py`).

This separation is non-negotiable per rule 04 ("Dataflow pluggable") and
rule 08 ("Mixing dataflow-specific logic into the generic GEMM / im2col
Python layer ... is forbidden").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataflows import WS
from .dataflows.base import DataflowPlugin


def matmul(
    A: np.ndarray,
    B: np.ndarray,
    dataflow: DataflowPlugin,
    pe_rows: int,
    pe_cols: int,
    work_dir: Path,
    **kwargs,
) -> np.ndarray:
    """Compute C = A @ B (INT32) on the given dataflow's SA."""
    return dataflow.matmul(
        A=A,
        B=B,
        pe_rows=pe_rows,
        pe_cols=pe_cols,
        work_dir=work_dir,
        **kwargs,
    )


def ws_matmul(
    A: np.ndarray,
    B: np.ndarray,
    pe_rows: int,
    pe_cols: int,
    work_dir: Path,
    max_m_tile: int = 64,
    timeout_sec: float = 60.0,
) -> np.ndarray:
    """Backward-compat alias for the WS plugin's matmul.

    New code should call `matmul(A, B, dataflow=WS, ...)` directly.
    """
    return WS.matmul(
        A=A,
        B=B,
        pe_rows=pe_rows,
        pe_cols=pe_cols,
        work_dir=work_dir,
        max_m_tile=max_m_tile,
        timeout_sec=timeout_sec,
    )
