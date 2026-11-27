"""The fault library as a computation instead of a simulation (R31, constructive).

`empirical_tile_mask` runs a golden and a faulty `vvp` and diffs the two output
tensors. R31 proves — exactly, on integer arithmetic, and gate-checked on real
RTL for all nine register classes — that the answer it returns is

    { cell in predict_tile_mask(task) : cooperand_at(cell) != 0 }

so the same set can be computed. This module is that computation. It is a drop-in
peer of `empirical_tile_mask`, minus `work_dir`: everything downstream (extent
clip, inverse col2im, `pattern_shape`, `residency_cycles`) is already shared pure
Python in `worker.py`, so agreement on this one set makes the two engines produce
byte-identical library rows.

## Why the argument is exact, and where it stops being exact

A bit-b flip changes the operand by exactly `+/-2^b` (two's-complement XOR), so
the error each consuming MAC deposits is `co_operand * (+/-2^b)`. The accumulator
does NOT saturate but it DOES wrap, so the honest statement is that a cell is
invisible iff its error is `0 mod 2^32`. For an operand strike
`|e| = |co| * 2^7 <= 2^14`; for a partial_sum MSB strike `|e| = 2^31`. Neither is
`0 mod 2^32`, so "invisible iff co_operand == 0" holds.

That reasoning has three preconditions, and each is a live tripwire rather than a
formality:

  1. **One strike, one bit.** Two errors summing to `0 mod 2^32` is reachable
     the moment the fault model admits multi-bit or multi-strike faults. R31 must
     be re-derived if any D-rule widens the model.
  2. **Exact integer accumulation** (rule 08: INT8 operands, INT32 accumulator,
     no requantization inside the SA). A saturating or rounding accumulator
     breaks the biconditional in both directions.
  3. **The formulas match the silicon at the geometry in use.** This is the one
     that is not self-evident: `predict_tile_mask` is pinned to the RTL by gates,
     and those gates define the geometry over which this module may be trusted.
     See `tests/test_gate13_analytical_engine.py`.

## Deliberately not vectorized

The obvious optimization is to note that a held-operand support is a contiguous
index range and replace the per-cell loop with one fancy-index. Measured need
says otherwise: the whole campaign is ~475 M coordinates, and the cell-wise loop
costs minutes against the ~16 min `predict_tile_mask` itself already takes. A
vectorized path would be a second implementation of the index conventions that
`cooperand_at` alone is gate-tested for — a real divergence risk bought for no
measurable time. If profiling ever justifies it, the vectorized result must be
pinned equal to this loop before it is used.
"""

from __future__ import annotations

import numpy as np

from .cooperand import cooperand_at
from .routing import Register, TileDims, predict_tile_mask


def analytical_tile_mask(
    dataflow: str,
    pe_r: int,
    pe_c: int,
    register: Register | int,
    cycle: int,
    tile: TileDims,
    *,
    A: np.ndarray,
    B: np.ndarray,
) -> set[tuple[int, int]]:
    """Corrupted `(i, j)` cells of the GEMM output tile, computed not simulated.

    Signature mirrors `empirical_tile_mask` (same argument order and the same
    `A=` / `B=` keywords) so `worker.py` can dispatch between the two engines
    without reshaping its call site.

    `A` and `B` are the per-pass operand slices the caller already builds for the
    simulator — `golden_cache.LayerData.tile_for_pass_*`. Passing anything else
    silently changes which co-operands are consulted, which is why the caller
    must not re-derive them here.
    """
    if not isinstance(register, Register):
        register = Register(int(register))

    predicted = predict_tile_mask(dataflow, pe_r, pe_c, register, cycle, tile)

    # A partial_sum strike is additive: it reaches its cell whatever the data is,
    # so there is nothing to filter. cooperand_at returns None for it, and
    # treating None as "no co-operand, therefore drop" would silently empty every
    # psum row.
    if register == Register.PSUM:
        return predicted

    return {
        cell for cell in predicted
        if cooperand_at(dataflow, pe_r, pe_c, register, cycle, tile,
                        cell, A, B) != 0
    }
