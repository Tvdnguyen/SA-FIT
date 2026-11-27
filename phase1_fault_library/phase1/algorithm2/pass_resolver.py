"""Map a global cycle (T_map coordinate) to the SA pass that emitted it.

`TMap.meta["pass_cycle_counts"]` is the ordered list of cycle counts per
SA pass. The global cycle of an event is

    global_cycle = sum(pass_cycle_counts[:p]) + local_cycle

so resolving the inverse requires a one-time prefix-sum + binary search.

Each dataflow plugin's `matmul()` loops over tile indices in a fixed,
dataflow-specific order; we mirror that here exactly:

  WS: for m_chunk in M: for k_tile in K: for n_tile in N
        → pass_idx = m * NK*NN + k * NN + n
        → tile shape: (m_chunk_size,  PE_COLS)         (M streams)
  IS: for n_chunk in N: for m_tile in M: for k_tile in K
        → pass_idx = n * NM*NK + m * NK + k
        → tile shape: (PE_ROWS,       n_chunk_size)    (N streams)
  OS: for m_tile in M: for n_tile in N: for k_chunk in K
        → pass_idx = m * NN*NK + n * NK + k
        → tile shape: (PE_ROWS,       PE_COLS)         (K streams, output reused)

The plugin's `max_{m,n,k}_tile` flag caps the streamed dimension per pass.
The defaults match the plugin defaults (max_m_tile=64 for WS, etc.).
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass, field
from itertools import accumulate
from typing import Sequence


@dataclass(frozen=True)
class PassCoords:
    """Per-pass tile indices for any of WS / IS / OS.

    `local_cycle` is in **faulty-TB cycle_idx** convention (the same one
    `routing.predict_tile_mask` and `empirical.empirical_tile_mask` accept):
        cycle_idx 1   = load posedge (w_load / in_load / clear)
        cycle_idx 2..= compute posedges
    T_map's `global_cycle` uses GOLDEN-TB posedge counting which is offset
    by one (golden posedge 1 = rst-release, 2 = load, 3..= compute). The
    `-1` translation happens inside `resolve()`.
    """
    pass_idx: int
    m_chunk_idx: int   # index of the m-chunk this pass touches
    k_tile: int        # index of the k-tile this pass touches
    n_tile: int        # index of the n-tile this pass touches
    local_cycle: int   # faulty-TB cycle_idx within this pass (see above)


@dataclass
class PassMap:
    """Pass bookkeeping for a single (layer, dataflow) run.

    Built from (`gemm_M`, `gemm_K`, `gemm_N`, PE size, max-tile cap). The
    `pass_cycle_counts` comes from `T_map.meta["pass_cycle_counts"]` and is
    used to convert global → (pass, local).
    """
    dataflow: str
    pass_cycle_counts: Sequence[int]
    # Number of *passes* along each axis (loop iteration count).
    n_m_chunks: int    # number of M-chunks (or M-tiles for IS/OS)
    n_k_tiles: int    # number of K-tiles  (or K-chunks for OS)
    n_n_tiles: int    # number of N-tiles  (or N-chunks for IS)
    # Per-pass chunk SIZES (the Verilog M_TILE / N_TILE / K_TILE param values).
    # These also drive the tile coordinate offset back to layer GEMM.
    m_chunk_size: int  # M_TILE for WS; PE_ROWS for IS/OS
    k_chunk_size: int  # PE_ROWS for WS; PE_COLS for IS; K_TILE for OS
    n_chunk_size: int  # PE_COLS for WS; N_TILE for IS; PE_COLS for OS

    _prefix_sum: list[int] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._prefix_sum = [0] + list(accumulate(self.pass_cycle_counts))
        if self.n_passes != len(self.pass_cycle_counts):
            raise ValueError(
                f"pass_cycle_counts has {len(self.pass_cycle_counts)} entries "
                f"but ({self.n_m_chunks} m × {self.n_k_tiles} k × "
                f"{self.n_n_tiles} n) = {self.n_passes}"
            )

    @property
    def n_passes(self) -> int:
        return self.n_m_chunks * self.n_k_tiles * self.n_n_tiles

    @property
    def total_cycles(self) -> int:
        return self._prefix_sum[-1] if self._prefix_sum else 0

    # ---- pass-index ↔ tile coords (dataflow-specific loop nesting) ---------

    def _pack_pass_idx(self, m: int, k: int, n: int) -> int:
        if self.dataflow == "WS":
            return m * (self.n_k_tiles * self.n_n_tiles) + k * self.n_n_tiles + n
        if self.dataflow == "IS":
            return n * (self.n_m_chunks * self.n_k_tiles) + m * self.n_k_tiles + k
        if self.dataflow == "OS":
            return m * (self.n_n_tiles * self.n_k_tiles) + n * self.n_k_tiles + k
        raise ValueError(f"unknown dataflow {self.dataflow!r}")

    def _unpack_pass_idx(self, pass_idx: int) -> tuple[int, int, int]:
        """Return (m_chunk_idx, k_tile, n_tile) for a given pass index."""
        if self.dataflow == "WS":
            # for m: for k: for n
            m, rem = divmod(pass_idx, self.n_k_tiles * self.n_n_tiles)
            k, n = divmod(rem, self.n_n_tiles)
        elif self.dataflow == "IS":
            # for n: for m: for k
            n, rem = divmod(pass_idx, self.n_m_chunks * self.n_k_tiles)
            m, k = divmod(rem, self.n_k_tiles)
        elif self.dataflow == "OS":
            # for m: for n: for k
            m, rem = divmod(pass_idx, self.n_n_tiles * self.n_k_tiles)
            n, k = divmod(rem, self.n_k_tiles)
        else:
            raise ValueError(f"unknown dataflow {self.dataflow!r}")
        return m, k, n

    # ---- public API ---------------------------------------------------------

    def resolve(self, global_cycle: int) -> PassCoords:
        """Find which pass owns `global_cycle` and decompose into tile coords.

        T_map cycles are 1-indexed golden-TB posedge counts:
            posedge 1   = rst-release  (T_map filters out: a=b=0)
            posedge 2   = load posedge (T_map filters out: gate=1)
            posedge 3..= compute       (real T_map entries)
        So valid global_cycle range is [1, total_cycles].

        `bisect_left` (NOT `bisect_right`) is used to land cycle X at the
        pass whose prefix-sum *just less than* X — i.e. the last cycle of
        pass p (= prefix_sum[p+1]) belongs to pass p, not pass p+1. Using
        bisect_right was a Gate 12 bug that pushed last-cycle entries into
        the next pass with local_cycle=0.

        Returns local_cycle in faulty-TB cycle_idx convention (= golden
        posedge - 1), so routing.predict_tile_mask and the SBATCH
        faulty-RTL +INJECT_CYCLE both see the same intended cycle.
        """
        if not (1 <= global_cycle <= self.total_cycles):
            raise ValueError(
                f"global_cycle={global_cycle} outside [1, {self.total_cycles}] "
                "(T_map cycles are 1-indexed golden-TB posedges)"
            )
        idx = bisect_left(self._prefix_sum, global_cycle) - 1
        if idx < 0:
            idx = 0
        if idx >= self.n_passes:
            idx = self.n_passes - 1
        t_map_local = global_cycle - self._prefix_sum[idx]
        # golden TB posedge → faulty TB cycle_idx
        faulty_cycle_idx = t_map_local - 1
        m, k, n = self._unpack_pass_idx(idx)
        return PassCoords(
            pass_idx=idx,
            m_chunk_idx=m,
            k_tile=k,
            n_tile=n,
            local_cycle=faulty_cycle_idx,
        )

    # ---- tile-mask → layer-GEMM offset (dataflow-aware) --------------------

    def pass_bounds(self, pass_idx: int) -> tuple[int, int]:
        """Global golden-posedge bounds of one pass: ``(load_cycle, last_cycle)``.

        Within a pass the golden testbench emits ``t_map_local = 1`` for the
        rst/settle posedge and ``t_map_local = 2`` for the load posedge
        (``w_load`` / ``in_load`` / ``clear``); compute posedges follow. So the
        load lands at ``prefix_sum[p] + 2`` and the pass ends at
        ``prefix_sum[p+1]``.

        Needed by the residency computation (SEU-INJ-SPEC-2.1 R29): a held
        register's exposure starts at its load, not at its first MAC, and an OS
        accumulator stays exposed until the pass drains.
        """
        if not (0 <= pass_idx < self.n_passes):
            raise IndexError(
                f"pass_idx={pass_idx} out of range [0,{self.n_passes})"
            )
        return self._prefix_sum[pass_idx] + 2, self._prefix_sum[pass_idx + 1]

    def tile_offset(self, coords: PassCoords) -> tuple[int, int]:
        """Return (m_offset, n_offset) for shifting a tile-local (i, j) mask
        into the layer-level GEMM coordinate frame.

        For all three dataflows the tile output dimensions are:
            (m_chunk_size, n_chunk_size)
        so the offset is `(coords.m_chunk_idx * m_chunk_size,
                            coords.n_tile     * n_chunk_size)` — except for
        IS/OS where the M-axis pass count is `n_m_chunks = M_pad / PE_ROWS`
        and m_chunk_size = PE_ROWS, so the formulas collapse identically.
        """
        m_offset = coords.m_chunk_idx * self.m_chunk_size
        n_offset = coords.n_tile      * self.n_chunk_size
        return m_offset, n_offset

    # ---- construction from TMap metadata -----------------------------------

    @classmethod
    def from_tmap_meta(
        cls,
        meta: dict,
        dataflow: str,
        pe_rows: int,
        pe_cols: int,
        *,
        max_m_tile: int = 64,  # WS plugin default
        max_n_tile: int = 64,  # IS plugin default
        max_k_tile: int = 64,  # OS plugin default
    ) -> "PassMap":
        """Reconstruct a PassMap from `TMap.meta` + the plugin's tiling."""
        M = int(meta["gemm_M"])
        K = int(meta["gemm_K"])
        N = int(meta["gemm_N"])

        if dataflow == "WS":
            m_chunk_size = min(M, max_m_tile)
            n_m_chunks   = math.ceil(M / m_chunk_size) if m_chunk_size else 0
            n_k_tiles    = math.ceil(K / pe_rows)
            n_n_tiles    = math.ceil(N / pe_cols)
            k_chunk_size = pe_rows
            n_chunk_size = pe_cols
        elif dataflow == "IS":
            n_chunk_size = min(N, max_n_tile)
            n_n_tiles    = math.ceil(N / n_chunk_size) if n_chunk_size else 0
            n_m_chunks   = math.ceil(M / pe_rows)
            n_k_tiles    = math.ceil(K / pe_cols)
            m_chunk_size = pe_rows
            k_chunk_size = pe_cols
        elif dataflow == "OS":
            k_chunk_size = min(K, max_k_tile)
            n_k_tiles    = math.ceil(K / k_chunk_size) if k_chunk_size else 0
            n_m_chunks   = math.ceil(M / pe_rows)
            n_n_tiles    = math.ceil(N / pe_cols)
            m_chunk_size = pe_rows
            n_chunk_size = pe_cols
        else:
            raise ValueError(f"unknown dataflow {dataflow!r}")

        return cls(
            dataflow=dataflow,
            pass_cycle_counts=list(meta.get("pass_cycle_counts", [])),
            n_m_chunks=n_m_chunks,
            n_k_tiles=n_k_tiles,
            n_n_tiles=n_n_tiles,
            m_chunk_size=m_chunk_size,
            k_chunk_size=k_chunk_size,
            n_chunk_size=n_chunk_size,
        )
