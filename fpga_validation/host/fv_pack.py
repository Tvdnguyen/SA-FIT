"""Host side of the FPGA replay: one systolic-array pass as a list of bus operations.

The same operations drive the board (through PYNQ MMIO) and the gate testbench
(through a text program read by tb_fv.v), so the sequence that runs on the
board is the sequence that the gate compares with the simulation RTL.

Stimulus layout follows ``phase1.fault_mapping.empirical._stimulus_shapes``:
  WS: A (M_TILE, PE_ROWS) streamed, B (PE_ROWS, PE_COLS) stationary.
  IS: A (PE_ROWS, PE_COLS) stationary, B (PE_COLS, N_TILE) streamed.
  OS: A (PE_ROWS, K_TILE) and B (K_TILE, PE_COLS), both streamed.
The streamed bus of compute cycle k is built exactly as tb_sa_<df>_faulty.v
builds it, and the output is read back with the testbench's capture indices.

Only numpy is used, so the module runs on the board's ARM as it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REG_INPUT, REG_WEIGHT, REG_PSUM = 0, 1, 2
REG_BITS = {REG_INPUT: 8, REG_WEIGHT: 8, REG_PSUM: 32}


def set_acc_bits(w: int) -> None:
    """Accumulator width of the design on the board (fv_core ACC_BITS)."""
    if not 16 <= w <= 32:
        raise ValueError(f"accumulator width {w} outside 16..32")
    REG_BITS[REG_PSUM] = w

# fv_core word map
R_CTRL, R_LEN, R_INJ_EN, R_INJ_CYCLE, R_INJ_PE, R_INJ_REG, R_INJ_BIT = range(7)
R_INFO, R_DEPTH, R_NCOMP, R_RUNS = 7, 8, 9, 10
REGION_REG, REGION_STREAM, REGION_STAT, REGION_OUT, REGION_FIN = range(5)

OP_WRITE, OP_START, OP_READ = 0, 1, 2


@dataclass(frozen=True)
class Upset:
    """One single-bit upset: register ``reg`` of PE(pe_r, pe_c), bit ``bit``,
    at ``cycle`` in the numbering of the simulation testbenches (1 = load or
    clear edge, k+2 = k-th compute edge)."""
    pe_r: int
    pe_c: int
    reg: int
    bit: int
    cycle: int

    def check(self, rows: int, cols: int) -> None:
        if not (0 <= self.pe_r < rows and 0 <= self.pe_c < cols):
            raise ValueError(f"PE outside the array: {self}")
        if self.reg not in REG_BITS or not 0 <= self.bit < REG_BITS[self.reg]:
            raise ValueError(f"bad register or bit: {self}")
        if self.cycle < 1:
            raise ValueError(f"cycle must be >= 1: {self}")


def word_addr(region: int, lane: int, index: int) -> int:
    if not (0 <= region < 8 and 0 <= lane < 16 and 0 <= index < 4096):
        raise ValueError(f"address out of range: {region} {lane} {index}")
    return (region << 16) | (lane << 12) | index


def tile_length(df: str, A: np.ndarray, B: np.ndarray) -> int:
    if df == "WS":
        return A.shape[0]
    if df == "IS":
        return B.shape[1]
    if df == "OS":
        return A.shape[1]
    raise ValueError(f"unknown dataflow {df!r}")


def n_compute(rows: int, cols: int, length: int) -> int:
    return length + rows + cols - 2


def _check_shapes(df: str, A: np.ndarray, B: np.ndarray, rows: int, cols: int) -> None:
    if A.dtype != np.int8 or B.dtype != np.int8:
        raise TypeError("A and B must be int8")
    if df == "WS":
        ok = A.shape[1] == rows and B.shape == (rows, cols)
    elif df == "IS":
        ok = A.shape == (rows, cols) and B.shape[0] == cols
    elif df == "OS":
        ok = A.shape[0] == rows and B.shape[1] == cols and A.shape[1] == B.shape[0]
    else:
        raise ValueError(f"unknown dataflow {df!r}")
    if not ok:
        raise ValueError(f"{df}: shapes A{A.shape} B{B.shape} do not fit {rows}x{cols}")


def _pack_bytes(values: np.ndarray) -> np.ndarray:
    """int8 bytes -> uint32 words, lowest byte first, zero padded."""
    b = values.astype(np.int8).view(np.uint8).ravel()
    pad = (-len(b)) % 4
    if pad:
        b = np.concatenate([b, np.zeros(pad, np.uint8)])
    return b.view("<u4").astype(np.uint32)


def stationary_words(df: str, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Operands latched at the load edge, PE r*cols+c at byte r*cols+c."""
    if df == "WS":
        return _pack_bytes(B)
    if df == "IS":
        return _pack_bytes(A)
    return np.zeros(0, np.uint32)


def stream_bytes(df: str, A: np.ndarray, B: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """(L, lanes*4) int8: the streamed bus of every compute cycle."""
    length = tile_length(df, A, B)
    L = n_compute(rows, cols, length)
    width = rows if df == "WS" else cols if df == "IS" else rows + cols
    vec = np.zeros((L, width), np.int8)
    for k in range(L):
        if df == "WS":
            for r in range(rows):
                m = k - r
                if 0 <= m < length:
                    vec[k, r] = A[m, r]
        elif df == "IS":
            for c in range(cols):
                j = k - c
                if 0 <= j < length:
                    vec[k, c] = B[c, j]
        else:
            for r in range(rows):
                kk = k - r
                if 0 <= kk < length:
                    vec[k, r] = A[r, kk]
            for c in range(cols):
                kk = k - c
                if 0 <= kk < length:
                    vec[k, rows + c] = B[kk, c]
    return vec


def stream_words(df: str, A: np.ndarray, B: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """(lanes, L) uint32: lane l of cycle k holds bytes 4l..4l+3 of the bus."""
    vec = stream_bytes(df, A, B, rows, cols)
    L, width = vec.shape
    lanes = (width + 3) // 4
    padded = np.zeros((L, lanes * 4), np.int8)
    padded[:, :width] = vec
    return padded.view(np.uint8).reshape(L, lanes, 4).copy().view("<u4")[:, :, 0].T.astype(np.uint32)


def program(df: str, A: np.ndarray, B: np.ndarray, rows: int, cols: int,
            upset: Upset | None) -> list[tuple[int, int, int]]:
    """Bus operations of one pass: configure, load operands, start, read back."""
    _check_shapes(df, A, B, rows, cols)
    length = tile_length(df, A, B)
    L = n_compute(rows, cols, length)
    if L > 4096:
        raise ValueError(f"{L} compute cycles exceed the 12-bit index")
    ops: list[tuple[int, int, int]] = []

    def w(addr: int, val: int) -> None:
        ops.append((OP_WRITE, addr, int(val) & 0xFFFFFFFF))

    w(word_addr(REGION_REG, 0, R_LEN), length)
    if upset is None:
        w(word_addr(REGION_REG, 0, R_INJ_EN), 0)
    else:
        upset.check(rows, cols)
        w(word_addr(REGION_REG, 0, R_INJ_CYCLE), upset.cycle)
        w(word_addr(REGION_REG, 0, R_INJ_PE), upset.pe_r | (upset.pe_c << 8))
        w(word_addr(REGION_REG, 0, R_INJ_REG), upset.reg)
        w(word_addr(REGION_REG, 0, R_INJ_BIT), upset.bit)
        w(word_addr(REGION_REG, 0, R_INJ_EN), 1)
    for i, v in enumerate(stationary_words(df, A, B)):
        w(word_addr(REGION_STAT, 0, i), v)
    sw = stream_words(df, A, B, rows, cols)
    for lane in range(sw.shape[0]):
        for k in range(L):
            w(word_addr(REGION_STREAM, lane, k), sw[lane, k])
    ops.append((OP_START, word_addr(REGION_REG, 0, R_CTRL), 1))
    for addr in output_addresses(df, rows, cols, length):
        ops.append((OP_READ, addr, 0))
    return ops


def output_addresses(df: str, rows: int, cols: int, length: int) -> list[int]:
    L = n_compute(rows, cols, length)
    if df == "OS":
        return [word_addr(REGION_FIN, 0, p) for p in range(rows * cols)]
    lanes = cols if df == "WS" else rows
    return [word_addr(REGION_OUT, lane, k) for lane in range(lanes) for k in range(L)]


def unpack_output(df: str, words: list[int] | np.ndarray, rows: int, cols: int,
                  length: int) -> np.ndarray:
    """Read-back words (in ``output_addresses`` order) -> output tile, int32."""
    v = np.asarray(words, dtype=np.uint32).view(np.int32)
    L = n_compute(rows, cols, length)
    if df == "OS":
        return v.reshape(rows, cols).copy()
    if df == "WS":
        mem = v.reshape(cols, L)
        out = np.zeros((length, cols), np.int32)
        for c in range(cols):
            for m in range(length):
                out[m, c] = mem[c, m + rows - 1 + c]
        return out
    mem = v.reshape(rows, L)
    out = np.zeros((rows, length), np.int32)
    for r in range(rows):
        for j in range(length):
            out[r, j] = mem[r, j + r + cols - 1]
    return out


def write_program_file(path, ops: list[tuple[int, int, int]]) -> None:
    """Text program for tb_fv.v: one 'op addr data' line, hex."""
    with open(path, "w") as f:
        for op, addr, val in ops:
            f.write(f"{op:x} {addr:x} {val:x}\n")
