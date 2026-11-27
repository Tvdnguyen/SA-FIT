"""The golden-output cache must be a pure speed change.

`empirical_tile_mask` runs the SA twice per task: once golden, once faulty. The
golden run does not see pe_r / pe_c / register / cycle, so it is constant across
every task of one SA pass — and it was being re-simulated for each of them,
which the task profiler measured as half of a campaign that is 92-95% simulator
time.

Memoizing it is only legitimate if the masks come out identical, so this gate
computes the same masks twice — cache disabled, then cache enabled — and
requires exact equality. A caching bug here would silently corrupt every library
row, so this test guards the optimization, not the simulator.
"""

from __future__ import annotations

import numpy as np
import pytest

from phase1.fault_mapping import empirical as emp
from phase1.fault_mapping.routing import Register, TileDims

PE_ROWS = PE_COLS = 4
SEEDS = (0, 1, 2)


def _stimulus(dataflow: str, tile: TileDims, seed: int):
    """Random NON-ZERO int8 operands (rule 08: zeros mask injected faults)."""
    a_shape, b_shape = emp._stimulus_shapes(dataflow, tile)
    rng = np.random.default_rng(seed)

    def draw(shape):
        v = rng.integers(-128, 128, size=shape, dtype=np.int64)
        while np.any(v == 0):
            v = np.where(v == 0, rng.integers(-128, 128, size=shape,
                                              dtype=np.int64), v)
        return v.astype(np.int8)

    return draw(a_shape), draw(b_shape)


def _tile(dataflow: str) -> TileDims:
    return TileDims(pe_rows=PE_ROWS, pe_cols=PE_COLS,
                    m_tile=4, n_tile=4, k_tile=4)


def _sweep(dataflow: str, tile: TileDims, A, B, work_dir) -> dict:
    """Mask for every (PE, register, cycle) in a small but non-degenerate set."""
    out = {}
    for pe_r in range(PE_ROWS):
        for pe_c in range(PE_COLS):
            for reg in (Register.INPUT, Register.WEIGHT, Register.PSUM):
                for cycle in (2, 3, 4):
                    out[(pe_r, pe_c, int(reg), cycle)] = emp.empirical_tile_mask(
                        dataflow, pe_r, pe_c, reg, cycle, tile,
                        A=A, B=B, work_dir=work_dir,
                    )
    return out


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
@pytest.mark.parametrize("seed", SEEDS)
def test_cached_and_uncached_masks_are_identical(tmp_path, dataflow, seed):
    tile = _tile(dataflow)
    A, B = _stimulus(dataflow, tile, seed)

    # Cache OFF: max size 0 means every insert is evicted immediately, so the
    # golden run happens per call exactly as it did before the optimization.
    emp._GOLDEN_CACHE.clear()
    emp._GOLDEN_STATS.update(hit=0, miss=0)
    saved_max = emp._GOLDEN_CACHE_MAX
    emp._GOLDEN_CACHE_MAX = 0
    try:
        uncached = _sweep(dataflow, tile, A, B, tmp_path / "off")
        assert emp._GOLDEN_STATS["hit"] == 0, "cache was not actually disabled"
        n_calls = emp._GOLDEN_STATS["miss"]
    finally:
        emp._GOLDEN_CACHE_MAX = saved_max

    emp._GOLDEN_CACHE.clear()
    emp._GOLDEN_STATS.update(hit=0, miss=0)
    cached = _sweep(dataflow, tile, A, B, tmp_path / "on")

    assert cached == uncached, (
        f"[{dataflow} seed={seed}] the golden cache changed the masks. "
        "Differing keys: "
        + str(sorted(k for k in uncached if uncached[k] != cached.get(k))[:5])
    )
    assert emp._GOLDEN_STATS["miss"] == 1, (
        f"expected exactly one golden simulation for a fixed (tile, A, B), got "
        f"{emp._GOLDEN_STATS['miss']} — the cache key is over-specified."
    )
    assert emp._GOLDEN_STATS["hit"] == n_calls - 1


@pytest.mark.parametrize("dataflow", ["WS", "IS", "OS"])
def test_cache_key_separates_different_stimulus(tmp_path, dataflow):
    """Different operands must not share a cached golden output."""
    tile = _tile(dataflow)
    emp._GOLDEN_CACHE.clear()
    emp._GOLDEN_STATS.update(hit=0, miss=0)
    for seed in (0, 1):
        A, B = _stimulus(dataflow, tile, seed)
        emp.empirical_tile_mask(dataflow, 0, 0, Register.PSUM, 2, tile,
                                A=A, B=B, work_dir=tmp_path / f"s{seed}")
    assert emp._GOLDEN_STATS["miss"] == 2, (
        "two distinct stimulus pairs collided in the golden cache — the key "
        "must include the operand contents."
    )
