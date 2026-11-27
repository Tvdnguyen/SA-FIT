"""Algorithm 2 — Parallel Fault Injection Campaign (proposal §3.1.2).

For a given `(model, dataflow, layer, PE size)`, enumerate every fault
trial `(PE_r, PE_c, register, cycle)` from the layer's `T_map` and run
the faulty SA RTL to record the corrupted feature-map coordinates.
Output is one Parquet file per layer, frozen schema in `parquet_schema.py`.

Designed for **embarrassingly-parallel sharded execution** on a SLURM
cluster (Concordia Speed):

  Each SLURM array task is a single "shard" that processes a slice of
  the layer's task list, writes its own Parquet shard, and exits.
  A separate merge step combines all shards into the canonical per-layer
  Parquet file.

Top-level entry points:

  - `enumerate_tasks(tmap)`              — flatten T_map into list[Task]
  - `LayerData.from_model(...)`          — build A, B, golden tiles for a layer
  - `process_task(task, layer_data, ...)`— run faulty SA + spatial map + classify
  - `phase1.algorithm2.shard_runner`     — CLI: one shard
  - `phase1.algorithm2.merge`            — CLI: combine shards
"""

from .tasks import Task, REGISTER_NAMES, enumerate_tasks
from .pass_resolver import PassMap
from .golden_cache import LayerData
from .worker import process_task, ProcessTaskResult
from .parquet_schema import (
    LIBRARY_SCHEMA,
    row_to_arrow,
    write_shard,
)

__all__ = [
    "Task",
    "REGISTER_NAMES",
    "enumerate_tasks",
    "PassMap",
    "LayerData",
    "process_task",
    "ProcessTaskResult",
    "LIBRARY_SCHEMA",
    "row_to_arrow",
    "write_shard",
]
