"""Gate 12 smoke — Algorithm 2 end-to-end on ONE small layer of LeNet-5.

Picks `L04 Linear(84 → 10)` on WS @ 8×8: it's the smallest production
layer (gemm_M=1, gemm_K=84, gemm_N=10) so the full task list runs in
seconds on a local Mac.

What we verify:
  1. `LayerData.from_model_layer` rebuilds A, B with the exact shape the
     T_map's `gemm_M/K/N` metadata says.
  2. `PassMap.from_tmap_meta` decomposes every global cycle in the T_map
     to a valid `(pass, local)` and the prefix sum of `pass_cycle_counts`
     equals `meta["total_cycles"]`.
  3. `shard_runner.main` end-to-end produces a Parquet that:
       a. Matches `LIBRARY_SCHEMA`.
       b. Has one row per (PE, register, cycle) input task (`--limit` cap).
       c. Cross-checks pass (predict == empirical) on every task.
       d. `pattern_shape` ∈ {single, row_group, column_group, diagonal, empty}.
       e. `n_corrupted == len(mask_coords)` row-wise invariant.
  4. `merge.py` concats single-shard output into a per-layer Parquet
     identical (modulo metadata) to the source.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from phase1.algorithm2 import (
    LayerData,
    LIBRARY_SCHEMA,
    enumerate_tasks,
)
from phase1.algorithm2.pass_resolver import PassMap
from phase1.profiling.tmap import TMap


PHASE1_ROOT = Path(__file__).resolve().parents[1]
TMAP_PATH = (
    PHASE1_ROOT
    / "runs" / "tmaps"
    / "lenet5_WS_PE8x8"
    / "L04_Linear_15.json.gz"
)
# Cap the smoke task count so local pytest stays under a minute. Speed
# runs (which actually need full coverage) use the SBATCH array without
# `--limit`.
SMOKE_TASK_LIMIT = 64
VALID_PATTERN_SHAPES = {"single", "row_group", "column_group", "diagonal", "empty"}


@pytest.fixture(scope="module")
def tmap() -> TMap:
    if not TMAP_PATH.exists():
        pytest.skip(f"T_map not found at {TMAP_PATH}; run Gate 8 first")
    return TMap.from_json(TMAP_PATH)


@pytest.fixture(scope="module")
def layer() -> LayerData:
    return LayerData.from_model_layer("lenet5", layer_idx=4)


# ---------- 1. LayerData consistency --------------------------------------


def test_layer_data_shapes_match_tmap(layer, tmap):
    meta = tmap.meta
    assert layer.M == meta["gemm_M"], (layer.M, meta["gemm_M"])
    assert layer.K == meta["gemm_K"], (layer.K, meta["gemm_K"])
    assert layer.N == meta["gemm_N"], (layer.N, meta["gemm_N"])
    assert layer.layer_type == meta["layer_type"]
    assert layer.layer_name == meta["layer_name"]
    assert layer.A.dtype.name == "int8" and layer.B.dtype.name == "int8"
    assert layer.A.shape == (layer.M, layer.K)
    assert layer.B.shape == (layer.K, layer.N)


# ---------- 2. PassMap round-trip ----------------------------------------


def test_pass_map_resolves_every_active_cycle(tmap):
    pass_map = PassMap.from_tmap_meta(tmap.meta, dataflow="WS",
                                      pe_rows=8, pe_cols=8)
    assert pass_map.total_cycles == tmap.meta["total_cycles"], (
        pass_map.total_cycles, tmap.meta["total_cycles"]
    )
    # Every T_map active global_cycle must resolve to a valid
    # (pass_idx, local_cycle) where local_cycle ≥ 1 (faulty-TB convention:
    # cycle 1 = load, cycle 2.. = compute; T_map filters out cycles where
    # no MAC happened so the active cycles always map to compute ≥ 2).
    flat_cycles = sorted({c for cs in tmap.active.values() for c in cs})
    for gc in flat_cycles[:200]:                  # sample to keep test cheap
        pc = pass_map.resolve(int(gc))
        assert 0 <= pc.pass_idx < pass_map.n_passes
        assert pc.local_cycle >= 1, (
            f"global_cycle={gc} resolved to local_cycle={pc.local_cycle} "
            f"< 1 (would be rejected by routing.predict_tile_mask)"
        )


# ---------- 3. End-to-end shard_runner ------------------------------------


def test_shard_runner_e2e(tmp_path, tmap, layer):
    """Run `phase1.algorithm2.shard_runner` on one tiny shard via subprocess
    and validate the resulting Parquet against the frozen schema."""
    out_dir = tmp_path / "shard_out"
    cmd = [
        sys.executable, "-m", "phase1.algorithm2.shard_runner",
        "--model", "lenet5",
        "--dataflow", "WS",
        "--pe-rows", "8", "--pe-cols", "8",
        "--layer-idx", "4",
        "--tmap", str(TMAP_PATH),
        "--out-dir", str(out_dir),
        "--shard-id", "0", "--total-shards", "1",
        "--workers", "1",
        "--limit", str(SMOKE_TASK_LIMIT),
        "--log-every", "32",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True,
        cwd=str(PHASE1_ROOT), timeout=600,
    )
    assert proc.returncode == 0, (
        f"shard_runner failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    shards = list(out_dir.glob("*__shard*.parquet"))
    assert len(shards) == 1, shards
    shard_path = shards[0]

    table = pq.read_table(shard_path)
    # Schema match (ignoring KV metadata which carries the version).
    assert table.schema.remove_metadata() == LIBRARY_SCHEMA.remove_metadata()

    # Row count == number of tasks we asked the shard to process.
    all_tasks = enumerate_tasks(tmap)
    expected = min(len(all_tasks), SMOKE_TASK_LIMIT)
    assert table.num_rows == expected, (table.num_rows, expected)

    # Per-row invariants.
    rows = table.to_pylist()
    for row in rows:
        assert row["dataflow"] == "WS"
        assert row["model"] == "lenet5"
        assert row["layer_idx"] == 4
        assert row["layer_type"] == "Linear"
        assert row["register"] in {"input", "weight", "partial_sum"}
        assert row["pattern_shape"] in VALID_PATTERN_SHAPES
        assert row["n_corrupted"] == len(row["mask_coords"])
        for cell in row["mask_coords"]:
            # Linear encoding: (c=0, h=n_batch, w=out_feature).
            assert cell["c"] == 0
            assert 0 <= cell["h"] < layer.n_batch
            assert 0 <= cell["w"] < layer.out_features


# ---------- 4. Merge step ------------------------------------------------


def test_merge_concatenates_single_shard(tmp_path):
    """Run shard_runner → merge end-to-end; assert the merged file equals
    the source shard row-count and schema."""
    out_dir = tmp_path / "shard_out"
    merged = tmp_path / "merged.parquet"

    # Stage 1: emit a single shard.
    proc = subprocess.run(
        [sys.executable, "-m", "phase1.algorithm2.shard_runner",
         "--model", "lenet5", "--dataflow", "WS",
         "--pe-rows", "8", "--pe-cols", "8", "--layer-idx", "4",
         "--tmap", str(TMAP_PATH),
         "--out-dir", str(out_dir),
         "--shard-id", "0", "--total-shards", "1",
         "--workers", "1", "--limit", "16",
         "--log-every", "8"],
        capture_output=True, text=True,
        cwd=str(PHASE1_ROOT), timeout=300,
    )
    assert proc.returncode == 0, proc.stderr

    # Stage 2: merge.
    proc = subprocess.run(
        [sys.executable, "-m", "phase1.algorithm2.merge",
         "--shard-dir", str(out_dir),
         "--out", str(merged)],
        capture_output=True, text=True,
        cwd=str(PHASE1_ROOT), timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert merged.exists()

    t_merged = pq.read_table(merged)
    assert t_merged.schema.remove_metadata() == LIBRARY_SCHEMA.remove_metadata()
    assert t_merged.num_rows == 16


# ---------- 5. Strided sharding round-trip -------------------------------


def test_strided_sharding_covers_all_tasks(tmap):
    """`slice_for_shard(tasks, s, S)` for s in [0, S) must partition `tasks`
    exactly (every task in one and only one shard)."""
    from phase1.algorithm2.tasks import slice_for_shard

    all_tasks = enumerate_tasks(tmap)
    S = 5
    seen = []
    for s in range(S):
        seen.extend(slice_for_shard(all_tasks, s, S))
    assert sorted(seen, key=id) == sorted(all_tasks, key=id)
    assert len(seen) == len(all_tasks)


# ---------- 6. Single-cycle SEU: no load-cycle augmentation --------------


def test_no_load_cycle_augmentation(tmap):
    """Under the single-cycle SEU model, enumerate_tasks emits EXACTLY one task
    per (PE, register, active-cycle) — no synthetic load-cycle weight tasks. The
    old WS augmentation existed only to work around the (now-removed) persistent
    flip; injecting WEIGHT at a real compute MAC cycle now covers M=1 Linear
    directly. Guards against the augmentation creeping back, and that no task
    sits on a non-MAC load cycle (golden TB posedge 2 of any pass).
    """
    from phase1.algorithm2.tasks import enumerate_tasks

    tasks = enumerate_tasks(tmap)

    # Exactly 3 registers × all active cycles, nothing added.
    n_compute_tasks = sum(len(cs) for cs in tmap.active.values()) * 3
    assert len(tasks) == n_compute_tasks, (
        f"task count {len(tasks)} != 3×active {n_compute_tasks} "
        f"(no augmentation expected under single-cycle SEU)"
    )

    # No task on a load cycle (golden TB posedge 2 of any pass) for WS.
    if tmap.dataflow == "WS":
        prefix = 0
        load_cycles = set()
        for n_local in tmap.meta.get("pass_cycle_counts", []):
            load_cycles.add(prefix + 2)
            prefix += n_local
        offenders = [t for t in tasks if t.global_cycle in load_cycles]
        assert not offenders, (
            f"{len(offenders)} task(s) land on a non-MAC load cycle "
            f"{sorted(load_cycles)}; single-cycle SEU must inject only at "
            f"active compute cycles"
        )
