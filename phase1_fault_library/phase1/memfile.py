"""Helpers to read/write Verilog $readmemh / decimal output files.

Conventions used by Phase 1 testbenches:
  - Input  .mem files: hex, one INT8 (two's complement, two hex chars) per line.
                       Loaded into RTL via $readmemh.
  - Output .txt files: signed decimal INT32, one value per line, written by the
                       testbench via $fwrite("%0d\\n", ...).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .constants import IN_BITS, ACC_BITS


def write_int8_mem(path: Path, values: Iterable[int]) -> None:
    """Write signed INT8 values to a $readmemh-compatible hex file."""
    mask = (1 << IN_BITS) - 1
    lines = []
    for v in values:
        if not (-(1 << (IN_BITS - 1)) <= int(v) <= (1 << (IN_BITS - 1)) - 1):
            raise ValueError(f"value {v} out of signed INT8 range")
        lines.append(f"{int(v) & mask:0{IN_BITS // 4}x}")
    Path(path).write_text("\n".join(lines) + "\n")


def read_signed_decimal(path: Path) -> list[int]:
    """Read a file of signed decimal integers (one per line)."""
    raw = Path(path).read_text().split()
    return [int(tok) for tok in raw if tok]


def write_int8_matrix_mem(path: Path, mat: np.ndarray) -> None:
    """Write a 2D INT8 matrix to a $readmemh hex file in row-major order."""
    if mat.dtype != np.int8 and mat.dtype != np.int32:
        raise TypeError(f"expected int8/int32 matrix, got {mat.dtype}")
    write_int8_mem(path, mat.ravel().tolist())


def read_int32_matrix_decimal(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Read a decimal-signed file into a 2D INT32 matrix in row-major order."""
    vals = read_signed_decimal(path)
    expected = shape[0] * shape[1]
    if len(vals) != expected:
        raise ValueError(
            f"file {path} has {len(vals)} values, expected {expected} for shape {shape}"
        )
    return np.array(vals, dtype=np.int32).reshape(shape)
