"""The line a single-event upset moves the pre-activation along.

One upset of bit ``b`` changes the struck register by ``sigma * 2^b`` with one
sign ``sigma`` (the bit was 0 or 1; bit 7 of an operand and bit 31 of the
accumulator carry the weight ``-2^b`` and give the same set). The multiplier is
exact and every corrupted cell takes one product of the struck value, so cell
``m`` moves by ``sigma * 2^b * c_m`` INT units, ``c_m`` being the clean
co-operand the struck value meets (``layer_data.cooperands``); an accumulator
flip moves its one cell by ``sigma * 2^b``. In the twin one INT unit is
``s_a * s_w = A * W / 127^2``. The faulty pre-activation is therefore the point
``t = sigma`` of the segment ``z + t*d``, ``t in [-1, 1]``, with ``d`` read from
the library coordinates (cells, ``k_index``) and the clean context, never from
the struck value. The requantizer pins each corrupted cell between its rails.
"""

from __future__ import annotations

import numpy as np

from phase2.layer_data import cooperands

INT8_MAX = 127
PSUM = 2


def unit(AW: float) -> float:
    """Twin value of one INT32 unit of the layer: ``s_a * s_w``."""
    return float(AW) / (INT8_MAX * INT8_MAX)


def directions(ld, reg: np.ndarray, bit: np.ndarray, rows: np.ndarray, cells: np.ndarray,
               img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """``d`` on every corrupted cell; ``rows`` maps each cell to its sample.

    ``reg``, ``bit``, ``img`` and ``k`` are per sample (``k`` is ignored for the
    accumulator). Operand cells meeting a padded receptive field get ``d = 0``.
    """
    reg = np.asarray(reg, np.int64)
    bit = np.asarray(bit, np.int64)
    rows = np.asarray(rows, np.int64)
    cells = np.asarray(cells, np.int64)
    if np.any(bit < 0) or np.any(bit[reg < PSUM] > 7) or np.any(bit > 31):
        raise ValueError("bit outside the register width")
    psum_rows = np.flatnonzero(reg == PSUM)
    if psum_rows.size and np.any(np.bincount(rows, minlength=reg.size)[psum_rows] > 1):
        raise ValueError("an accumulator upset reaches one cell")
    co = np.ones(cells.size, np.float64)
    for r in (0, 1):
        sel = reg[rows] == r
        if sel.any():
            co[sel] = cooperands(ld, r, cells[sel], np.asarray(img)[rows[sel]],
                                 np.asarray(k, np.int64)[rows[sel]]).astype(np.float64)
    return co * np.exp2(bit[rows].astype(np.float64)) * unit(ld.AW)


def rails(calib: dict, layer: int, mode: str, consumers, pool: str | None = None,
          pool_ranges: dict | None = None):
    """``(lo, hi)`` of a corrupted cell of ``layer``, or ``None`` on the output layer.

    ``mode="a"``: a multiplier requantizer writes INT8 at the operand scale of
    the GEMMs that read its tensor (``consumers``, from
    ``graph.Program.consumers``; behind a skip-add, the GEMMs that read the
    sum), so the upper rail is their calibrated range ``A`` and the lower one
    ``-128/127`` of it. When an average pooling lies on the way (``pool``,
    ``graph.Program.pool_on_path``), ``A`` was measured after the pooling, which
    shrinks it, so the upper rail is the pooling's input range instead:
    ``pool_ranges[pool]``, the largest magnitude at the pooling input over the
    calibration images (``seuline.poolrail``).
    """
    Lc = calib["layers"][str(layer)]
    if not Lc.get("has_downstream_requant", True):
        return None
    if mode == "a" and pool is not None:
        if not pool_ranges or pool not in pool_ranges:
            raise ValueError(f"layer {layer}: its requantizer feeds the consumers through the average "
                             f"pooling {pool!r}; give that pooling's input range (--pool-rails)")
        hi = float(pool_ranges[pool])
    elif mode == "a":
        ranges = {float(calib["layers"][str(c)]["A"]) for c in consumers}
        if len(ranges) != 1:
            raise NotImplementedError(f"layer {layer}: consumers {list(consumers)} carry the "
                                      f"operand ranges {sorted(ranges)}, not one scale")
        hi = ranges.pop()
    else:
        raise ValueError(f"unknown rail mode {mode!r}")
    return -hi * 128.0 / INT8_MAX, hi


def assert_no_wrap(K: int) -> None:
    """Every partial sum plus a flip of bit <= 30 stays inside INT32.

    The accumulator holds products only (bias is added after the array), so a
    clean partial sum is at most ``K * 127^2`` in magnitude and a corrupted
    product adds at most ``2^7 * 127``. A flip of bit 31 needs no such bound: its
    two results ``P -/+ 2^31`` are both endpoints of the segment.
    """
    if int(K) * INT8_MAX * INT8_MAX + 128 * INT8_MAX + 2 ** 30 >= 2 ** 31:
        raise OverflowError(f"reduction length {K}: a flip of bit 30 can wrap the accumulator")
