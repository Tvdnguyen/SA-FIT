"""The acceptance verifier itself, on a real produced Parquet.

`verify.py` decides whether a multi-day campaign is accepted, and until now
nothing tested it — every check could have been vacuously passing. This gate
runs the full Algorithm-2 chain on the smallest production layer (LeNet-5 WS
L04, 1,230 tasks), then:

  * requires a clean run to exit 0 with check #10 actually proving rows, not
    skipping them, and
  * plants two defects that only check #10 can see, and requires each to fail.

The planted defects matter more than the happy path. R31.1 (a stored cell the
routing model says is unreachable) and R31.2 (a cell that vanished even though
its co-operand was non-zero) are exactly the two ways the bit-independence
lemma can break, and both are invisible to checks #1-#9: schema, row count,
uniqueness and residency all stay perfectly well-formed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from phase1.algorithm2 import verify

PHASE1_ROOT = Path(__file__).resolve().parents[1]
TMAP = PHASE1_ROOT / "runs/tmaps/lenet5_WS_PE8x8/L04_Linear_15.json.gz"
LAYER_TAG = "L04_Linear_15"


@pytest.fixture(scope="module")
def parquet(tmp_path_factory) -> Path:
    """Full (unlimited) Algorithm-2 run of the smallest layer, then merge."""
    if not TMAP.exists():
        pytest.skip(f"T_map not found at {TMAP}; run Gate 8 first")
    out_dir = tmp_path_factory.mktemp("lib") / LAYER_TAG
    out_dir.mkdir(parents=True)
    cmd = [
        sys.executable, "-m", "phase1.algorithm2.shard_runner",
        "--model", "lenet5", "--dataflow", "WS",
        "--pe-rows", "8", "--pe-cols", "8",
        "--layer-idx", "4", "--tmap", str(TMAP),
        "--out-dir", str(out_dir),
        "--shard-id", "0", "--total-shards", "1",
        # Serial on purpose. Under `srun python -m pytest`, shard_runner's
        # ProcessPoolExecutor forks after torch is loaded and every worker
        # deadlocks at 0% CPU (observed on `matrix`, 30+ min, no progress).
        # Production submits shard_runner as the top-level process, where the
        # pool is fine; this gate is about the verifier, not the pool, so it
        # takes the path that cannot hang.
        "--workers", "1",
    ]
    subprocess.run(cmd, cwd=PHASE1_ROOT, check=True,
                   capture_output=True, text=True, timeout=1800)
    merged = out_dir.parent / f"{LAYER_TAG}.parquet"
    subprocess.run(
        [sys.executable, "-m", "phase1.algorithm2.merge",
         "--shard-dir", str(out_dir), "--out", str(merged)],
        cwd=PHASE1_ROOT, check=True, capture_output=True, text=True,
        timeout=600,
    )
    return merged


def _argv(path: Path, *extra: str) -> list[str]:
    return ["--parquet", str(path), "--tmap", str(TMAP),
            "--pe-rows", "8", "--pe-cols", "8", *extra]


def _rewrite(src: Path, dst: Path, mutate) -> Path:
    """Copy the Parquet with one row edited, schema + metadata preserved."""
    table = pq.read_table(src)
    cols = table.to_pydict()
    mutate(cols)
    pq.write_table(pa.Table.from_pydict(cols, schema=table.schema), dst)
    return dst


def test_clean_parquet_passes_every_check(parquet, capsys):
    rc = verify.main(_argv(parquet))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "all checks passed" in out
    # Check #10 must have done work. A verifier that silently proves nothing
    # is the failure mode this whole gate exists to rule out.
    assert "R31:" in out
    n_scanned = [l for l in out.splitlines() if "rows scanned" in l]
    assert n_scanned, out
    assert " 0 rows scanned" not in n_scanned[0], n_scanned[0]


def _first_row_with_multiple_coords(cols) -> int:
    for i, m in enumerate(cols["mask_coords"]):
        if len(m) >= 1:
            return i
    raise AssertionError("no row carries a coordinate")


def test_r31_2_catches_a_cell_that_vanished_without_a_zero(parquet, tmp_path,
                                                           capsys):
    """Delete a real corruption: its co-operand is non-zero, so it may not drop."""
    def mutate(cols):
        i = _first_row_with_multiple_coords(cols)
        cols["mask_coords"][i] = cols["mask_coords"][i][:-1]
        cols["n_corrupted"][i] = len(cols["mask_coords"][i])
        if cols["n_corrupted"][i] == 0:
            cols["pattern_shape"][i] = "empty"
        elif cols["n_corrupted"][i] == 1:
            cols["pattern_shape"][i] = "single"

    bad = _rewrite(parquet, tmp_path / "dropped.parquet", mutate)
    rc = verify.main(_argv(bad, "--r31-samples", "100000"))
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "R31.2" in out, out


def test_r31_1_catches_a_cell_outside_the_prediction(parquet, tmp_path,
                                                     capsys):
    """Add an unreachable cell: containment, the other half of the lemma."""
    def mutate(cols):
        # A partial_sum strike predicts EXACTLY one cell, so any second cell is
        # provably unreachable. Picking a streaming row instead would be a weak
        # test: its prediction spans the PE's whole downstream fan-out, so a
        # randomly offset cell often lands inside it and proves nothing.
        i = next(k for k in range(len(cols["register"]))
                 if cols["register"][k] == "partial_sum"
                 and cols["n_corrupted"][k] == 1)
        real = cols["mask_coords"][i][0]
        # Same layer bounds, so check #8 stays green and the failure is
        # attributable to R31.1 alone. L04 is Linear(84 -> 10): w is the
        # output feature.
        alien = {"c": 0, "h": 0, "w": (real["w"] + 5) % 10}
        cols["mask_coords"][i] = cols["mask_coords"][i] + [alien]
        cols["n_corrupted"][i] = 2
        cols["pattern_shape"][i] = "row_group"

    bad = _rewrite(parquet, tmp_path / "alien.parquet", mutate)
    rc = verify.main(_argv(bad, "--r31-samples", "100000"))
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "R31.1" in out, out
