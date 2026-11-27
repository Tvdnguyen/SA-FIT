"""Gate 15: the FPGA replay design against the simulation RTL of the library.

The design under test is fv_top (AXI4-Lite slave, tile sequencer, arrays of the
pe_<df>_mfault PEs), driven through the bus program of fv_pack.py, the same
program the board runs. Each property is checked per dataflow, bit-exact:

1. No upset: the output equals the golden pass of sa_<df>_faulty.v (Gate 11
   testbench, injection disabled), on 4x4 and 8x8 arrays and two tile lengths.
2. Sign-bit upset: equals sa_<df>_faulty.v for every PE, register and cycle
   of a 4x4 pass (the simulations that built the library flip that bit).
3. Any single bit: equals pe_<df>_mfault with the one-hot mask of that bit
   (Gate 14 path), on random upsets of 4x4 and 8x8 passes.
4. Back to back: several passes in one simulation, with and without upsets,
   each equal to its own reference, so no state leaks from one pass to the
   next on the board.

Run on Speed only (iverilog). PHASE1_ROOT points at phase1_fault_library.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
FV_ROOT = HERE.parent
PHASE1_ROOT = Path(os.environ.get("PHASE1_ROOT", FV_ROOT.parent / "phase1_fault_library"))
sys.path.insert(0, str(PHASE1_ROOT))
sys.path.insert(0, str(FV_ROOT / "host"))

from phase1.fault_mapping import TileDims, random_nonzero_int8  # noqa: E402
from phase1.fault_mapping.empirical import _run_one, _stimulus_shapes  # noqa: E402
from phase1.fault_mapping.mfault import Event, Strike, run_event  # noqa: E402
from phase1.sa_runner import RTL_DIR, mul_sources  # noqa: E402

import fv_pack as fp  # noqa: E402

DEPTH = 512
DFS = ("WS", "IS", "OS")
DF_CODE = {"WS": 0, "IS": 1, "OS": 2}
MASK_KEY = {fp.REG_INPUT: "m0", fp.REG_WEIGHT: "m1", fp.REG_PSUM: "m2"}
MSB = {fp.REG_INPUT: 7, fp.REG_WEIGHT: 7, fp.REG_PSUM: 31}

_BINS: dict[tuple[str, int], Path] = {}


def _tile(pe: int, length: int) -> TileDims:
    return TileDims(pe_rows=pe, pe_cols=pe, m_tile=length, n_tile=length, k_tile=length)


def _stimulus(df: str, pe: int, length: int, seed: int):
    rng = np.random.default_rng(seed)
    a_shape, b_shape = _stimulus_shapes(df, _tile(pe, length))
    return random_nonzero_int8(a_shape, rng), random_nonzero_int8(b_shape, rng)


def _compile(df: str, pe: int, root: Path) -> Path:
    key = (df, pe)
    if key in _BINS:
        return _BINS[key]
    out = root / f"fv_{df}_{pe}"
    out.mkdir(parents=True, exist_ok=True)
    sources = [
        *mul_sources(),
        RTL_DIR / "pe" / "pe_ws_mfault.v",
        RTL_DIR / "pe" / "pe_is_mfault.v",
        RTL_DIR / "pe" / "pe_os_mfault.v",
        FV_ROOT / "rtl" / "fv_array.v",
        FV_ROOT / "rtl" / "fv_core.v",
        FV_ROOT / "rtl" / "fv_top.v",
        FV_ROOT / "tb" / "tb_fv.v",
    ]
    cmd = ["iverilog", "-g2012", "-o", str(out / "sim"), "-s", "tb_fv",
           "-P", f"tb_fv.DF={DF_CODE[df]}", "-P", f"tb_fv.PE_ROWS={pe}",
           "-P", f"tb_fv.PE_COLS={pe}", "-P", f"tb_fv.DEPTH={DEPTH}",
           *map(str, sources)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"iverilog failed:\n{proc.stdout}\n{proc.stderr}"
    _BINS[key] = out / "sim"
    return out / "sim"


def _run_fv(df: str, pe: int, ops, work: Path, root: Path) -> list[int]:
    sim = _compile(df, pe, root)
    work.mkdir(parents=True, exist_ok=True)
    fp.write_program_file(work / "fv_prog.txt", ops)
    proc = subprocess.run(["vvp", str(sim), "+PROG=fv_prog.txt"], cwd=work,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0 and "FV_DONE" in proc.stdout, proc.stdout + proc.stderr
    assert "ERROR" not in proc.stdout, proc.stdout
    return [int(x, 16) for x in (work / "fv_out.txt").read_text().split()]


def _fv_pass(df, pe, A, B, upset, work, root) -> np.ndarray:
    words = _run_fv(df, pe, fp.program(df, A, B, pe, pe, upset), work, root)
    return fp.unpack_output(df, words, pe, pe, fp.tile_length(df, A, B))


def _faulty_ref(df, tile, A, B, upset, work) -> np.ndarray:
    if upset is None:
        plus = ("+INJECT_EN=0",)
    else:
        plus = ("+INJECT_EN=1", f"+INJECT_CYCLE={upset.cycle}", f"+INJECT_PE_R={upset.pe_r}",
                f"+INJECT_PE_C={upset.pe_c}", f"+INJECT_REG={upset.reg}")
    return _run_one(df, tile, A, B, work, inject_plusargs=plus)


def _mfault_ref(df, tile, A, B, upset, work) -> np.ndarray:
    strike = Strike(pe_r=upset.pe_r, pe_c=upset.pe_c, **{MASK_KEY[upset.reg]: 1 << upset.bit})
    return run_event(df, tile, A, B, work, Event(cycle=upset.cycle, strikes=(strike,)))


def _diff(a: np.ndarray, b: np.ndarray) -> str:
    idx = np.argwhere(a != b)
    if idx.size == 0:
        return "equal"
    i, j = idx[0]
    return f"first divergence at ({i},{j}): {a[i, j]} vs {b[i, j]}; {len(idx)} cells differ"


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("gate15")


def test_pack_layout_matches_tb_shapes():
    for df in DFS:
        A, B = _stimulus(df, 4, 5, 0)
        sw = fp.stream_words(df, A, B, 4, 4)
        assert sw.shape[1] == fp.n_compute(4, 4, 5)
        vec = fp.stream_bytes(df, A, B, 4, 4)
        back = sw.T.copy().view(np.uint8).view(np.int8).reshape(sw.shape[1], -1)[:, :vec.shape[1]]
        assert np.array_equal(back, vec)


@pytest.mark.parametrize("df", DFS)
@pytest.mark.parametrize("pe,length", [(4, 4), (4, 13), (8, 8), (8, 64)])
@pytest.mark.parametrize("seed", range(5))
def test_no_upset_is_golden(df, pe, length, seed, root):
    A, B = _stimulus(df, pe, length, seed)
    ref = _faulty_ref(df, _tile(pe, length), A, B, None, root / "ref")
    got = _fv_pass(df, pe, A, B, None, root / "fv", root)
    assert np.array_equal(ref, got), f"{df} pe={pe} len={length} seed={seed}: " + _diff(ref, got)


@pytest.mark.parametrize("df", DFS)
def test_sign_bit_matches_faulty_rtl_everywhere(df, root):
    pe, length = 4, 5
    A, B = _stimulus(df, pe, length, 7)
    tile = _tile(pe, length)
    last = fp.n_compute(pe, pe, length) + 1
    checked = 0
    for reg in (fp.REG_INPUT, fp.REG_WEIGHT, fp.REG_PSUM):
        for r in range(pe):
            for c in range(pe):
                for cyc in range(1, last + 1):
                    up = fp.Upset(pe_r=r, pe_c=c, reg=reg, bit=MSB[reg], cycle=cyc)
                    ref = _faulty_ref(df, tile, A, B, up, root / "ref")
                    got = _fv_pass(df, pe, A, B, up, root / "fv", root)
                    assert np.array_equal(ref, got), f"{df} {up}: " + _diff(ref, got)
                    checked += 1
    assert checked == 3 * pe * pe * last


@pytest.mark.parametrize("df", DFS)
@pytest.mark.parametrize("pe,length,n", [(4, 6, 150), (8, 64, 60)])
def test_any_bit_matches_multi_register_rtl(df, pe, length, n, root):
    rng = np.random.default_rng(1000 + pe + DF_CODE[df])
    A, B = _stimulus(df, pe, length, 11)
    tile = _tile(pe, length)
    last = fp.n_compute(pe, pe, length) + 1
    changed = 0
    for _ in range(n):
        reg = int(rng.integers(0, 3))
        up = fp.Upset(pe_r=int(rng.integers(0, pe)), pe_c=int(rng.integers(0, pe)), reg=reg,
                      bit=int(rng.integers(0, fp.REG_BITS[reg])), cycle=int(rng.integers(2, last + 1)))
        ref = _mfault_ref(df, tile, A, B, up, root / "mref")
        got = _fv_pass(df, pe, A, B, up, root / "fv", root)
        assert np.array_equal(ref, got), f"{df} {up}: " + _diff(ref, got)
        gold = _faulty_ref(df, tile, A, B, None, root / "ref")
        changed += int(not np.array_equal(gold, got))
    assert changed > 0, "no sampled upset changed the output; the test would not detect a dead injector"


@pytest.mark.parametrize("df", DFS)
def test_back_to_back_passes(df, root):
    pe = 4
    rng = np.random.default_rng(77)
    plan = []
    for i, length in enumerate((5, 9, 5, 7)):
        A, B = _stimulus(df, pe, length, 200 + i)
        last = fp.n_compute(pe, pe, length) + 1
        up = None if i % 2 else fp.Upset(pe_r=int(rng.integers(0, pe)), pe_c=int(rng.integers(0, pe)),
                                         reg=fp.REG_PSUM, bit=int(rng.integers(0, 32)),
                                         cycle=int(rng.integers(2, last + 1)))
        plan.append((A, B, length, up))
    ops = []
    for A, B, _, up in plan:
        ops += fp.program(df, A, B, pe, pe, up)
    words = _run_fv(df, pe, ops, root / "b2b", root)
    pos = 0
    for A, B, length, up in plan:
        nw = len(fp.output_addresses(df, pe, pe, length))
        got = fp.unpack_output(df, words[pos:pos + nw], pe, pe, length)
        pos += nw
        tile = _tile(pe, length)
        ref = (_faulty_ref(df, tile, A, B, None, root / "ref") if up is None
               else _mfault_ref(df, tile, A, B, up, root / "mref"))
        assert np.array_equal(ref, got), f"{df} len={length} {up}: " + _diff(ref, got)
    assert pos == len(words)
