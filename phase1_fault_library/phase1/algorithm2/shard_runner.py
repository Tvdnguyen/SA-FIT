"""CLI driver — process one shard of a layer's Algorithm 2 task list.

Usage:

    python -m phase1.algorithm2.shard_runner \
        --model      lenet5 \
        --dataflow   WS \
        --pe-rows    8  --pe-cols 8 \
        --layer-idx  4 \
        --tmap       runs/tmaps/lenet5_WS_PE8x8/L04_Linear_15.json.gz \
        --out-dir    runs/library/lenet5_WS_PE8x8/L04_Linear_15/ \
        --shard-id   0  --total-shards 1 \
        [--workers   1] \
        [--no-cross-check] \
        [--limit     1000]

Output: one Parquet shard `<layer_tag>__shard{NNNN}.parquet` under
`--out-dir`. Use `phase1.algorithm2.merge` afterwards to combine all
shards into the canonical `<layer_tag>.parquet`.

SLURM array idiom:

    sbatch --array=0-99 gate12_array.sh    # 100 shards in parallel
    # ↓ inside the script:
    python -m phase1.algorithm2.shard_runner ... \
        --shard-id $SLURM_ARRAY_TASK_ID --total-shards 100
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..fault_mapping.routing import Register
from ..profiling.tmap import TMap
from .golden_cache import LayerData
from .parquet_schema import row_to_arrow, write_shard
from .pass_resolver import PassMap
from .tasks import (
    REGISTER_NAMES,
    _REGISTERS_ORDERED,
    enumerate_tasks,
    residency_cycles_for_pe,
    slice_for_shard,
)

_REGISTER_BY_NAME = {name: reg for reg, name in REGISTER_NAMES.items()}
from .worker import ProcessTaskResult, process_task


def _build_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True,
                    choices=["lenet5", "traffic_sign_net", "small_resnet", "cifar_wide_kw",
                             "cifar_base_kw", "cifar_deep_kw", "cifar_colt", "resnet8", "alexnet", "kws_cnn", "vgg16"])
    ap.add_argument("--dataflow", required=True, choices=["WS", "IS", "OS"])
    ap.add_argument("--pe-rows", type=int, required=True)
    ap.add_argument("--pe-cols", type=int, required=True)
    ap.add_argument("--layer-idx", type=int, required=True)
    ap.add_argument("--tmap", type=Path, required=True,
                    help="path to the T_map .json.gz (Algorithm 1 output)")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="directory for per-shard Parquet files")
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--total-shards", type=int, required=True)
    ap.add_argument("--workers", type=int, default=1,
                    help="intra-shard process pool size (default 1 = serial)")
    ap.add_argument("--no-cross-check", action="store_true",
                    help="skip predict_tile_mask cross-check at each task")
    ap.add_argument("--limit", type=int, default=0,
                    help="if > 0, stop after this many tasks (smoke testing)")
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--input-seed", type=int, default=0)
    ap.add_argument("--scratch-root", type=Path, default=None,
                    help="parent dir for per-task scratch (default: $TMPDIR)")
    ap.add_argument("--log-every", type=int, default=100,
                    help="emit progress every N completed tasks")
    ap.add_argument("--engine", choices=["rtl", "analytical"], default="rtl",
                    help="how the tile mask is obtained. 'rtl' runs golden + "
                         "faulty vvp and diffs (ground truth). 'analytical' "
                         "computes it from R31 (see fault_mapping/analytical.py) "
                         "and is ~2 orders of magnitude faster, but is only as "
                         "trustworthy as Gate 13 at the geometry in use.")
    return ap


def _scratch_root(arg: Path | None) -> Path:
    """Where worker scratch dirs go. Prefer $TMPDIR (Speed: per-node SSD)."""
    if arg is not None:
        arg.mkdir(parents=True, exist_ok=True)
        return arg
    tmp = os.environ.get("TMPDIR")
    if tmp:
        root = Path(tmp) / "alg2_shard"
        root.mkdir(parents=True, exist_ok=True)
        return root
    root = Path("/tmp") / f"alg2_shard_{os.getpid()}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _task_runner(args_tuple):
    """Pool-friendly wrapper: rebuilds the small caches per worker.

    We re-instantiate LayerData + PassMap per worker because `multiprocessing`
    pickling of large numpy arrays is slower than re-running the small
    forward + im2col reproducer.
    """
    (task, model_name, layer_idx, model_seed, input_seed,
     dataflow, pe_rows, pe_cols, tmap_path_str, scratch_str,
     cross_check, task_idx, engine) = args_tuple

    # Per-worker singletons via module-level cache to avoid rebuilding.
    cache = _TASK_CACHE
    key = (model_name, layer_idx, model_seed, input_seed, dataflow,
           pe_rows, pe_cols)
    if cache.get("key") != key:
        layer = LayerData.from_model_layer(
            model_name, layer_idx,
            model_seed=model_seed, input_seed=input_seed,
        )
        tmap = TMap.from_json(Path(tmap_path_str))
        pass_map = PassMap.from_tmap_meta(
            tmap.meta, dataflow=dataflow,
            pe_rows=pe_rows, pe_cols=pe_cols,
        )
        cache["key"] = key
        cache["layer"] = layer
        cache["pass_map"] = pass_map

    # Per-WORKER scratch dir (not per-task). At 1.27M tasks, one-dir-per-task
    # creates 1.27M directories under a single parent — most filesystems slow
    # to a crawl past 50K-100K entries per dir, which is what hangs Speed.
    # Legacy pitfall 6 prescribes PID-scoped scratch *per worker*, not per task.
    # Sequential tasks within one worker overwrite weights.mem/inputs.mem in
    # place; no race because each worker is a separate process.
    # The analytical engine never writes .mem files, so it never needs a
    # scratch dir -- and creating one per worker would be the only filesystem
    # traffic in an otherwise pure-CPU run.
    work_dir = None
    if engine == "rtl":
        work_dir = cache.get("work_dir")
        if work_dir is None:
            work_dir = Path(scratch_str) / f"worker_{os.getpid()}"
            work_dir.mkdir(parents=True, exist_ok=True)
            cache["work_dir"] = work_dir

    return process_task(
        task=task,
        layer=cache["layer"],
        pass_map=cache["pass_map"],
        dataflow=dataflow,
        pe_rows=pe_rows,
        pe_cols=pe_cols,
        work_dir=work_dir,
        cross_check=cross_check,
        engine=engine,
    )


_TASK_CACHE: dict = {}


def main(argv: list[str] | None = None) -> int:
    args = _build_args().parse_args(argv)
    t0 = time.time()

    # 1. Load T_map, build pass map + layer data ONCE (used by all tasks).
    tmap = TMap.from_json(args.tmap)
    pass_map = PassMap.from_tmap_meta(
        tmap.meta, dataflow=args.dataflow,
        pe_rows=args.pe_rows, pe_cols=args.pe_cols,
    )
    layer = LayerData.from_model_layer(
        args.model, args.layer_idx,
        model_seed=args.model_seed, input_seed=args.input_seed,
    )

    # 2. Enumerate all tasks, take this shard's slice.
    all_tasks = enumerate_tasks(tmap)
    my_tasks = slice_for_shard(all_tasks, args.shard_id, args.total_shards)
    if args.limit > 0:
        my_tasks = my_tasks[: args.limit]

    print(f"[shard {args.shard_id}/{args.total_shards}] "
          f"model={args.model} L{args.layer_idx:02d} DF={args.dataflow} "
          f"PE={args.pe_rows}x{args.pe_cols} "
          f"my_tasks={len(my_tasks)} / total={len(all_tasks)} "
          f"workers={args.workers} cross_check={not args.no_cross_check}",
          flush=True)

    scratch = _scratch_root(args.scratch_root)
    cross_check = not args.no_cross_check
    results: list[ProcessTaskResult] = []

    if args.workers <= 1:
        # Serial path — single per-process scratch dir, no pickling overhead.
        serial_work_dir = None
        if args.engine == "rtl":
            serial_work_dir = scratch / f"serial_{os.getpid()}"
            serial_work_dir.mkdir(parents=True, exist_ok=True)
        for i, task in enumerate(my_tasks):
            r = process_task(
                task=task, layer=layer, pass_map=pass_map,
                dataflow=args.dataflow,
                pe_rows=args.pe_rows, pe_cols=args.pe_cols,
                work_dir=serial_work_dir, cross_check=cross_check,
                engine=args.engine,
            )
            results.append(r)
            if (i + 1) % args.log_every == 0:
                rate = (i + 1) / max(time.time() - t0, 1e-6)
                print(f"[shard {args.shard_id}] {i+1}/{len(my_tasks)} "
                      f"({rate:.1f} tasks/s)", flush=True)
    else:
        # Parallel path — bounded-window scheduler keeps at most workers*4
        # futures in flight, so we avoid O(N) submit + O(N) Future-bookkeeping
        # on millions of tasks. Heartbeat thread proves the main thread is
        # alive even before the first task completes.
        import threading
        from concurrent.futures import FIRST_COMPLETED, wait

        print(f"[shard {args.shard_id}] preparing pool (workers={args.workers}, "
              f"N={len(my_tasks)})...", flush=True)
        t_prep0 = time.time()

        inflight_cap = max(args.workers * 4, 64)
        task_iter = enumerate(my_tasks)

        done_counter = [0]
        stop_hb = threading.Event()

        def _heartbeat():
            t_hb0 = time.time()
            last = 0
            while not stop_hb.wait(60.0):
                d = done_counter[0]
                dt = time.time() - t_hb0
                inst_rate = (d - last) / 60.0
                last = d
                print(f"[shard {args.shard_id}] heartbeat @ {dt:.0f}s "
                      f"done={d}/{len(my_tasks)} ({inst_rate:.1f} tasks/s last 60s)",
                      flush=True)

        hb = threading.Thread(target=_heartbeat, daemon=True)
        hb.start()

        try:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                print(f"[shard {args.shard_id}] pool ready in "
                      f"{time.time()-t_prep0:.1f}s; priming {inflight_cap} futures",
                      flush=True)

                pending: set = set()
                for _ in range(inflight_cap):
                    try:
                        i, task = next(task_iter)
                    except StopIteration:
                        break
                    p = (task, args.model, args.layer_idx, args.model_seed,
                         args.input_seed, args.dataflow, args.pe_rows, args.pe_cols,
                         str(args.tmap), str(scratch), cross_check, i, args.engine)
                    pending.add(ex.submit(_task_runner, p))

                print(f"[shard {args.shard_id}] window primed; entering main loop",
                      flush=True)

                while pending:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        results.append(fut.result())
                        done_counter[0] += 1
                        d = done_counter[0]
                        if d % args.log_every == 0:
                            rate = d / max(time.time() - t0, 1e-6)
                            print(f"[shard {args.shard_id}] {d}/{len(my_tasks)} "
                                  f"({rate:.1f} tasks/s)", flush=True)
                        # Refill one-for-one to keep window bounded.
                        try:
                            i, task = next(task_iter)
                        except StopIteration:
                            continue
                        p = (task, args.model, args.layer_idx, args.model_seed,
                             args.input_seed, args.dataflow, args.pe_rows, args.pe_cols,
                             str(args.tmap), str(scratch), cross_check, i, args.engine)
                        pending.add(ex.submit(_task_runner, p))
        finally:
            stop_hb.set()
            hb.join(timeout=2.0)

    # 3. Residency weights (R29/R30). Computed from the T_map + pass schedule,
    #    per (PE, register) over that PE's FULL active-cycle list — not just
    #    this shard's slice, since a gap is defined against the previous active
    #    cycle regardless of which shard owns it.
    residency: dict[tuple[int, int, Register], dict[int, int]] = {}
    for (pe_r, pe_c), cycles in tmap.active.items():
        for reg in _REGISTERS_ORDERED:
            residency[(pe_r, pe_c, reg)] = residency_cycles_for_pe(
                cycles, reg, args.dataflow, pass_map,
            )

    # 4. Serialize to Parquet.
    # Sort first. The parallel scheduler completes futures out of order, so
    # without this the row order depends on --workers and on how the node was
    # loaded that day: two runs of the same shard produce different files, and
    # `diff` cannot tell a real regression from a scheduling accident.
    #
    # It is also worth 3x on disk. Measured on TrafficSignNet IS L02: the same
    # 1,961,664 rows and the same 30.2 MB of raw data compressed to 9.67 MB in
    # completion order and 3.18 MB in task order. Consecutive cycles of a held
    # register produce nested masks, which zstd exploits only while they stay
    # adjacent.
    results.sort(key=lambda r: (r.pe_r, r.pe_c, r.register_name, r.cycle))
    rows = [
        row_to_arrow(
            r,
            dataflow=args.dataflow,
            model=args.model,
            layer_idx=args.layer_idx,
            layer_name=layer.layer_name,
            layer_type=layer.layer_type,
            residency_cycles=residency[
                (r.pe_r, r.pe_c, _REGISTER_BY_NAME[r.register_name])
            ][r.cycle],
        )
        for r in results
    ]
    layer_tag = (
        f"L{args.layer_idx:02d}_{layer.layer_type}_"
        f"{layer.layer_name.replace('.', '_')}"
    )
    out_path = args.out_dir / f"{layer_tag}__shard{args.shard_id:04d}.parquet"
    write_shard(rows, out_path, generator=args.engine)

    elapsed = time.time() - t0
    print(f"[shard {args.shard_id}] DONE rows={len(rows)} "
          f"out={out_path} elapsed={elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
