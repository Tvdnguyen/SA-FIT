"""Dataflow plugin contract.

Per rule 04 ("Dataflow pluggable") and rule 08, the high-level operators
(`gemm.matmul`, `conv2d_via_sa`, `linear_via_sa`, `run_model_sa`) must not
contain any dataflow-specific logic. They take a `DataflowPlugin` and delegate
all dataflow specifics (which RTL to compile, mem-file layout, tiling order)
to it.

Adding a new dataflow = subclass `DataflowPlugin`, register an instance in
`dataflows.__init__`. No other code changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class DataflowPlugin(ABC):
    """Contract that every dataflow implementation must satisfy."""

    # ---- Identity / artifacts -------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier, e.g. 'WS' / 'IS' / 'OS'. Used in log filenames
        and pytest parametrize ids."""

    @property
    @abstractmethod
    def rtl_sources(self) -> list[Path]:
        """All Verilog files that make up the SA implementation for this
        dataflow (PE + array top, etc.). Does NOT include the testbench."""

    @property
    @abstractmethod
    def tb_file(self) -> Path:
        """Path to the SA testbench (tb_sa_<name>.v)."""

    @property
    @abstractmethod
    def top_module(self) -> str:
        """Name of the top-level testbench module passed to iverilog -s."""

    # ---- Behavior -------------------------------------------------------------

    @abstractmethod
    def matmul(
        self,
        A: np.ndarray,
        B: np.ndarray,
        pe_rows: int,
        pe_cols: int,
        work_dir: Path,
        **kwargs,
    ) -> np.ndarray:
        """Compute C = A @ B where A is (M, K) int8 and B is (K, N) int8.

        Returns C of shape (M, N) int32. Implementations handle their own
        K-/M-/N-tiling, .mem file writing, iverilog compile/run cycle, and
        partial-sum accumulation according to the dataflow's stationary-
        register semantics.

        `**kwargs` is for dataflow-specific tuning knobs (e.g. WS uses
        `max_m_tile`; IS uses `max_n_tile`; OS uses `max_k_tile`).
        """
