"""Gate 16: the board's layer tiling (fv_gemm) against the phase1 simulation drivers.

1. With the numpy backend, the assembled GEMM equals A @ B for shapes that hit
   every padding and chunking corner.
2. The passes are the drivers' passes: the same names and the same count as the
   pass directories that phase1/dataflows/<df>.matmul creates.
3. With the RTL backend (fv_top through tb_fv), the assembled GEMM equals the
   phase1 driver's RTL GEMM bit for bit, and one upset in one pass changes C
   exactly as the same upset injected into that pass of sa_<df>_faulty.

Run on Speed only (iverilog).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
FV_ROOT = HERE.parent
PHASE1_ROOT = Path(os.environ.get("PHASE1_ROOT", FV_ROOT.parent / "phase1_fault_library"))
sys.path.insert(0, str(PHASE1_ROOT))
sys.path.insert(0, str(FV_ROOT / "host"))
sys.path.insert(0, str(HERE))

from phase1.dataflows import IS as DF_IS, OS as DF_OS, WS as DF_WS  # noqa: E402
from phase1.fault_mapping import TileDims  # noqa: E402
from phase1.fault_mapping.empirical import _run_one  # noqa: E402

import fv_gemm as fg  # noqa: E402
import fv_pack as fp  # noqa: E402
from test_fv_gate import _run_fv  # noqa: E402

DRIVERS = {"WS": DF_WS, "IS": DF_IS, "OS": DF_OS}
SHAPES = [(5, 7, 3), (16, 16, 16), (70, 13, 9), (9, 130, 20), (33, 8, 65)]


def _rand(shape, rng):
    v = rng.integers(1, 128, size=shape) * rng.choice([-1, 1], size=shape)
    return v.astype(np.int8)


class TbBackend:
    def __init__(self, root: Path):
        self.root = root

    def run(self, df, A_sub, B_sub, rows, cols, upset=None):
        words = _run_fv(df, rows, fp.program(df, A_sub, B_sub, rows, cols, upset), self.root / "tbpass", self.root)
        return fp.unpack_output(df, words, rows, cols, fp.tile_length(df, A_sub, B_sub))


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("gate16")


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("pe", [4, 8])
@pytest.mark.parametrize("shape", SHAPES)
def test_numpy_assembly(df, pe, shape):
    rng = np.random.default_rng(sum(shape) + pe)
    M, K, N = shape
    A, B = _rand((M, K), rng), _rand((K, N), rng)
    C = fg.gemm(df, A, B, pe, pe, fg.NumpyBackend(), chunk=8)
    ref = A.astype(np.int32) @ B.astype(np.int32)
    assert np.array_equal(C, ref)


def _driver_pass_names(df, A, B, pe, chunk, work: Path) -> list[str]:
    kw = {"WS": "max_m_tile", "IS": "max_n_tile", "OS": "max_k_tile"}[df]
    DRIVERS[df].matmul(A, B, pe, pe, work, **{kw: chunk})
    return sorted(p.name for p in work.iterdir() if p.name.startswith("pass_"))


def _key_name(df, key: fg.PassKey) -> str:
    if df == "WS":
        return f"pass_m{key.m}_k{key.k}_n{key.n}"
    if df == "IS":
        return f"pass_n{key.n}_m{key.m}_k{key.k}"
    return f"pass_m{key.m}_n{key.n}_k{key.k}"


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
@pytest.mark.parametrize("shape", [(70, 13, 9), (9, 130, 20)])
def test_rtl_gemm_and_pass_names(df, shape, root):
    pe, chunk = 4, 16
    rng = np.random.default_rng(3 + sum(shape))
    M, K, N = shape
    A, B = _rand((M, K), rng), _rand((K, N), rng)
    work = root / f"drv_{df}_{M}_{K}_{N}"
    names = _driver_pass_names(df, A, B, pe, chunk, work)
    mine = sorted(_key_name(df, k) for k, *_ in fg.passes(df, A, B, pe, pe, chunk))
    assert names == mine
    ref = DRIVERS[df].matmul(A, B, pe, pe, root / f"drv2_{df}_{M}_{K}_{N}",
                             **{{"WS": "max_m_tile", "IS": "max_n_tile", "OS": "max_k_tile"}[df]: chunk})
    got = fg.gemm(df, A, B, pe, pe, TbBackend(root), chunk=chunk)
    assert np.array_equal(ref, got)


@pytest.mark.parametrize("df", ["WS", "IS", "OS"])
def test_upset_in_one_pass(df, root):
    pe, chunk = 4, 8
    rng = np.random.default_rng(91)
    M, K, N = 13, 11, 9
    A, B = _rand((M, K), rng), _rand((K, N), rng)
    plist = list(fg.passes(df, A, B, pe, pe, chunk))
    for trial in range(6):
        key, A_sub, B_sub, (kind, r0, r1, c0, c1) = plist[int(rng.integers(0, len(plist)))]
        length = fp.tile_length(df, A_sub, B_sub)
        up = fp.Upset(pe_r=int(rng.integers(0, pe)), pe_c=int(rng.integers(0, pe)), reg=fp.REG_PSUM,
                      bit=31, cycle=int(rng.integers(2, fp.n_compute(pe, pe, length) + 2)))
        got = fg.gemm(df, A, B, pe, pe, TbBackend(root), chunk=chunk, upset_at=(key, up))
        clean = A.astype(np.int32) @ B.astype(np.int32)
        tile = TileDims(pe_rows=pe, pe_cols=pe, m_tile=length, n_tile=length, k_tile=length)
        gold = _run_one(df, tile, A_sub, B_sub, root / "g", ("+INJECT_EN=0",))
        bad = _run_one(df, tile, A_sub, B_sub, root / "f", ("+INJECT_EN=1", f"+INJECT_CYCLE={up.cycle}",
                       f"+INJECT_PE_R={up.pe_r}", f"+INJECT_PE_C={up.pe_c}", f"+INJECT_REG={up.reg}"))
        delta_tile = (bad.astype(np.int64) - gold.astype(np.int64))
        if kind == "rows":
            delta_tile = delta_tile[: r1 - r0]
        elif kind == "cols":
            delta_tile = delta_tile[:, : c1 - c0]
        expect = np.zeros((A.shape[0] + 2 * pe, B.shape[1] + 2 * pe), np.int64)
        expect[r0:r1, c0:c1] = delta_tile
        expect = expect[: A.shape[0], : B.shape[1]]
        wrapped = (clean.astype(np.int64) + expect + 2**31) % 2**32 - 2**31
        assert np.array_equal(got.astype(np.int64), wrapped), f"{df} trial {trial} {key} {up}"
