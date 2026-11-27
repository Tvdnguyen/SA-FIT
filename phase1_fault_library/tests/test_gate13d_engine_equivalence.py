"""Gate 13d — the two engines produce the same library, end to end.

Gate 13 compares the two engines at the *tile mask* level. This one runs the
real driver twice over a real layer — `shard_runner --engine rtl` and
`--engine analytical` — and requires the merged Parquets to be row-identical.
That covers everything downstream of the mask (extent clip, inverse col2im,
`pattern_shape`, `residency_cycles`, serialization) which the tile-level gate
cannot see.

It also gives `compare_libraries.py` a real input, and then breaks it: a
comparator that cannot fail proves nothing, so the last test perturbs one
coordinate and requires a non-zero exit. Without that, "libraries identical"
would be an untested claim about the comparator rather than about the engines.

LeNet-5 WS L04 (Linear 84->10, 1,230 tasks) is the smallest production layer;
the RTL leg is the only slow part, at roughly a minute and a half.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from phase1.algorithm2 import compare_libraries

PHASE1_ROOT = Path(__file__).resolve().parents[1]
TMAP = PHASE1_ROOT / "runs/tmaps/lenet5_WS_PE8x8/L04_Linear_15.json.gz"
LAYER_TAG = "L04_Linear_15"


def _run_engine(root: Path, engine: str) -> Path:
    out_dir = root / engine / LAYER_TAG
    out_dir.mkdir(parents=True)
    cmd = [
        sys.executable, "-m", "phase1.algorithm2.shard_runner",
        "--model", "lenet5", "--dataflow", "WS",
        "--pe-rows", "8", "--pe-cols", "8",
        "--layer-idx", "4", "--tmap", str(TMAP),
        "--out-dir", str(out_dir),
        "--shard-id", "0", "--total-shards", "1",
        "--workers", "1", "--engine", engine,
    ]
    # The analytical engine derives its mask FROM predict_tile_mask, so the
    # cross-check would be circular and process_task refuses it.
    if engine == "analytical":
        cmd.append("--no-cross-check")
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


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    if not TMAP.exists():
        pytest.skip(f"T_map not found at {TMAP}; run Gate 8 first")
    root = tmp_path_factory.mktemp("engines")
    return _run_engine(root, "rtl"), _run_engine(root, "analytical")


def test_provenance_is_recorded(libraries):
    """A file must say which engine made it, or the comparison is unattributable."""
    rtl, ana = libraries
    def gen(p):
        md = pq.read_table(p).schema.metadata or {}
        return (md.get(b"phase1_library_generator") or b"").decode()
    assert gen(rtl) == "rtl"
    assert gen(ana) == "analytical"


def test_engines_agree_row_for_row(libraries, capsys):
    rtl, ana = libraries
    rc = compare_libraries.main(["--a", str(rtl), "--b", str(ana)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "row-identical" in out
    # Guard against a vacuous pass: an empty or truncated run would also
    # "agree". L04 has 410 active cycles x 3 registers.
    assert "identical rows      : 1,230" in out, out


def test_comparator_can_fail(libraries, tmp_path, capsys):
    """Perturb one coordinate; the comparator must notice."""
    rtl, ana = libraries
    table = pq.read_table(ana)
    cols = table.to_pydict()
    i = next(k for k, m in enumerate(cols["mask_coords"]) if len(m) == 1)
    cell = cols["mask_coords"][i][0]
    cols["mask_coords"][i] = [{"c": cell["c"], "h": cell["h"],
                               "w": (cell["w"] + 1) % 10}]
    bad = tmp_path / "perturbed.parquet"
    pq.write_table(pa.Table.from_pydict(cols, schema=table.schema), bad)

    rc = compare_libraries.main(["--a", str(rtl), "--b", str(bad)])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "mask mismatches     : 1" in out, out
