"""Gate L: the direction ``d`` of ``seuline.fault_line`` is the one the strike produces.

For every corrupted cell, ``sigma * d`` must equal the change of the cell when
bit ``b`` of the struck value flips, recomputed by ``exact_operand.check_delta``
through an explicit im2col (torch unfold) and the exact INT8 product table, with
``sigma`` taken from the struck value. That path shares no index arithmetic with
``layer_data.cooperands``. Each test names the wrong implementation it catches.
"""

from __future__ import annotations

import json
import os
import types
from pathlib import Path

import numpy as np
import pytest

from phase2.exact_operand import check_delta, exact_mul_table
from phase2.layer_data import LayerData, cooperands
from phase2.seuline.fault_line import assert_no_wrap, directions, rails, unit

MUL = exact_mul_table()


def layer_files(root, model: str, df: str, pe_rows: int, pe_cols: int) -> list[Path]:
    """The library files of one map, one per layer, in layer order."""
    d = Path(root) / f"{model}_{df}_PE{pe_rows}x{pe_cols}"
    files = sorted(d.glob("L[0-9][0-9]_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no library files under {d}")
    idx = [int(f.name[1:3]) for f in files]
    if idx != list(range(len(files))):
        raise ValueError(f"{d}: layer files are not L00..L{len(files) - 1:02d}: {idx}")
    return files


def _sigma(v: np.ndarray, bit: int) -> np.ndarray:
    """Sign of the flip of bit ``bit`` of each INT8 value: +1 if the bit was 0."""
    u = np.asarray(v, np.int64) & 0xFF
    f = u ^ (1 << bit)
    sv = np.where(u < 128, u, u - 256)
    sf = np.where(f < 128, f, f - 256)
    return (sf - sv) // (1 << bit)


def _conv_layer(rng, pad):
    C_in, kh, kw, H_in, W_in, C_out = 3, 3, 3, 6, 6, 4
    H = H_in + 2 * pad - kh + 1
    xq = rng.integers(-127, 128, size=(2, C_in, H_in, W_in)).astype(np.int16)
    wq = rng.integers(-127, 128, size=(C_out, C_in * kh * kw)).astype(np.int16)
    return LayerData(Z=np.zeros((2, C_out * H * H), np.float32), shape=(C_out, H, H), f2=None,
                     AW=0.37, z_sat=1.0, wq=wq, xq=xq,
                     geom=(C_in, kh, kw, 1, 1, pad, pad, 1, 1))


def _linear_layer(rng):
    xq = rng.integers(-127, 128, size=(2, 20)).astype(np.int16)
    wq = rng.integers(-127, 128, size=(6, 20)).astype(np.int16)
    return LayerData(Z=np.zeros((2, 6), np.float32), shape=(6,), f2=None, AW=0.37, z_sat=1.0,
                     wq=wq, xq=xq, geom=None)


def _rows(ld, reg, rng, n):
    """``n`` synthetic library rows with the routing shape of each register."""
    rows, cells, img, k = [], [], [], []
    K = ld.wq.shape[1]
    for s in range(n):
        img.append(int(rng.integers(0, 2)))
        k.append(int(rng.integers(0, K)))
        if ld.geom is None:
            c = rng.choice(ld.shape[0], size=int(rng.integers(1, ld.shape[0] + 1)), replace=False)
            cc = c if reg == 0 else np.full(1, c[0])
        else:
            C, H, W = ld.shape
            if reg == 0:        # one spatial position, several output channels
                m = int(rng.integers(0, H * W))
                ch = rng.choice(C, size=int(rng.integers(1, C + 1)), replace=False)
                cc = ch * H * W + m
            else:               # one output channel, several spatial positions
                ch = int(rng.integers(0, C))
                ms = rng.choice(H * W, size=int(rng.integers(1, 9)), replace=False)
                cc = ch * H * W + ms
        rows += [s] * len(cc)
        cells += list(cc)
    return np.array(rows), np.array(cells), np.array(img), np.array(k)


def _check(ld, reg, bit, rows, cells, img, k):
    n = img.size
    d = directions(ld, np.full(n, reg), np.full(n, bit), rows, cells, img, k)
    v = cooperands(ld, 1 - reg, cells, img[rows], k[rows])
    sig = _sigma(v, bit)
    have = np.unique(rows)
    out = check_delta(ld, ("input", "weight")[reg], bit,
                      {s: cells[rows == s] for s in have}, {s: k[s] for s in have},
                      {s: img[s] for s in have},
                      {s: (sig * d)[rows == s] for s in have}, MUL)
    return out, d


@pytest.mark.parametrize("pad", [0, 1])
@pytest.mark.parametrize("reg", [0, 1])
@pytest.mark.parametrize("bit", [0, 3, 6, 7])
def test_operand_direction_matches_unfold_flip_conv(pad, reg, bit):
    # Wrong: input/weight roles swapped, a wrong k convention (C_in, kh, kw order),
    # a padded receptive field read as data, bit 7 treated as +128 only.
    rng = np.random.default_rng([pad, reg, bit])
    ld = _conv_layer(rng, pad)
    out, d = _check(ld, reg, bit, *_rows(ld, reg, rng, 200))
    assert out["pass"], out
    if pad and reg == 1:
        assert np.any(d == 0), "a padded receptive field must give d = 0 somewhere"


@pytest.mark.parametrize("reg", [0, 1])
@pytest.mark.parametrize("bit", [0, 5, 7])
def test_operand_direction_matches_flip_linear(reg, bit):
    # Wrong: a Linear layer read through the conv geometry.
    rng = np.random.default_rng([9, reg, bit])
    ld = _linear_layer(rng)
    out, _ = _check(ld, reg, bit, *_rows(ld, reg, rng, 200))
    assert out["pass"], out


@pytest.mark.parametrize("bit", [0, 1, 15, 30, 31])
def test_accumulator_direction(bit):
    # Wrong: an accumulator flip scaled by a co-operand, or bit 31 given 2^31 - 1.
    rng = np.random.default_rng(bit)
    ld = _conv_layer(rng, 1)
    n = 50
    rows = np.arange(n)
    cells = rng.integers(0, ld.Z.shape[1], size=n)
    d = directions(ld, np.full(n, 2), np.full(n, bit), rows, cells, np.zeros(n, int),
                   np.zeros(n, int))
    assert np.all(d == 2.0 ** bit * unit(ld.AW))


def test_accumulator_reaches_one_cell():
    # Wrong: an accumulator row with two cells accepted silently.
    ld = _conv_layer(np.random.default_rng(0), 1)
    with pytest.raises(ValueError):
        directions(ld, np.array([2]), np.array([3]), np.array([0, 0]), np.array([1, 2]),
                   np.array([0]), np.array([0]))


def test_bits_nest_on_one_line():
    # Wrong: a direction that is not linear in 2^b (the ladder would not nest).
    rng = np.random.default_rng(3)
    ld = _conv_layer(rng, 1)
    rows, cells, img, k = _rows(ld, 0, rng, 50)
    n = img.size
    d0 = directions(ld, np.zeros(n, int), np.zeros(n, int), rows, cells, img, k)
    for b in range(1, 8):
        db = directions(ld, np.zeros(n, int), np.full(n, b), rows, cells, img, k)
        assert np.array_equal(db, d0 * 2.0 ** b)


def test_rails_modes():
    # Wrong: rail (a) read from the struck layer instead of the next operand's range.
    calib = {"layers": {"0": {"A": 1.0, "W": 1.0, "z_sat": 5.0, "has_downstream_requant": True},
                        "1": {"A": 3.5, "W": 1.0, "z_sat": 9.0, "has_downstream_requant": True},
                        "2": {"A": 3.5, "W": 1.0, "z_sat": 9.0, "has_downstream_requant": True},
                        "3": {"A": 2.0, "W": 1.0, "z_sat": 9.0, "has_downstream_requant": False}}}
    assert rails(calib, 0, "a", (1,)) == (-3.5 * 128 / 127, 3.5)
    assert rails(calib, 0, "a", (1, 2)) == (-3.5 * 128 / 127, 3.5)
    assert rails(calib, 3, "a", ()) is None
    with pytest.raises(NotImplementedError):
        rails(calib, 0, "a", (1, 3))


def test_no_wrap_bound():
    # Wrong: a reduction long enough to wrap INT32 accepted.
    assert_no_wrap(8192)
    with pytest.raises(OverflowError):
        assert_no_wrap(70_000)


# --------------------------------------------------------------------------- #
# Real libraries (Speed): schema-4 rows, trained weights, test images          #
# --------------------------------------------------------------------------- #
MAIN = Path(os.environ.get("SEULINE_MAIN", "/nonexistent"))
LIB = Path(os.environ.get("SEULINE_LIB", str(MAIN / "runs/2026-10-09/pooled_main/library_v4")))
REAL = [("lenet5", "phase2.models.lenet5_float:LeNet5Float", "LeNet5Float_mnist.pt", "mnist", 5),
        ("traffic_sign_net", "phase2.models.traffic_sign_net_float:TrafficSignNetFloat",
         "TrafficSignNetFloat_gtsrb.pt", "gtsrb", 5)]


@pytest.mark.parametrize("spec", REAL, ids=[r[0] for r in REAL])
def test_real_library_rows(spec, tmp_path):
    # Wrong: anything above on the real k_index convention of each dataflow, and
    # a mask whose cells do not share one struck operand.
    import pyarrow.parquet as pq
    import torch

    from phase2.exact_operand import layer_data_for, load_twin_test
    from phase2.layer_data import LayerPool

    name, module, ckpt, dsn, n_layers = spec
    calib_p = MAIN / "runs/calib" / f"{name}.calib.json"
    dfs = [df for df in ("IS", "OS", "WS") if (LIB / f"{name}_{df}_PE8x8").exists()]
    if not dfs or not calib_p.exists():
        pytest.skip(f"no library or calibration for {name} under {LIB}")
    calib = json.loads(calib_p.read_text())
    args = types.SimpleNamespace(model_module=module, checkpoint=str(MAIN / "ckpts" / ckpt),
                                 dataset=str(MAIN / "data"), dataset_name=dsn)
    dev = torch.device("cpu")
    twin, X, y_all, _clean = load_twin_test(args, dev)
    X, y_all = X[:256], y_all[:256]
    report = {}
    for l in range(n_layers):
        ld, _info = layer_data_for(twin, X, y_all, calib, l, dev)
        assert_no_wrap(ld.wq.shape[1])
        for df in dfs:
            table = pq.read_table(layer_files(LIB, name, df, 8, 8)[l],
                                  columns=["PE_r", "PE_c", "register", "residency_cycles",
                                           "mask_coords", "k_index"])
            regs = table["register"].to_numpy(zero_copy_only=False)
            rng = np.random.default_rng([l, ord(df[0])])
            for r, reg in enumerate(("input", "weight", "partial_sum")):
                idx = np.flatnonzero(regs == reg)
                if idx.size == 0:
                    continue
                pick = rng.choice(idx, size=min(64, idx.size), replace=False)
                sub = table.take(pick)
                pool = LayerPool.from_table(sub, n_total=2 ** 62, pe_cols=8, n_pe=64,
                                            shape=tuple(ld.shape), layer_idx=l)
                rows, cells = pool.cells_of(np.arange(len(pick)))
                sizes = np.bincount(rows, minlength=len(pick))
                report[f"{df}_L{l:02d}_{reg}"] = {"rows": int(len(pick)),
                                                  "max_cells": int(sizes.max(initial=0)),
                                                  "empty": int((sizes == 0).sum())}
                if rows.size == 0:
                    continue
                img = rng.integers(0, len(y_all), size=len(pick))
                k = sub["k_index"].to_numpy().astype(np.int64)
                if r == 2:
                    assert sizes.max() <= 1
                    for bit in (0, 16, 31):
                        d = directions(ld, np.full(len(pick), 2), np.full(len(pick), bit), rows,
                                       cells, img, k)
                        assert np.all(d == 2.0 ** bit * unit(ld.AW))
                    continue
                for bit in (0, 3, 7):
                    out, _ = _check(ld, r, bit, rows, cells, img, k)
                    assert out["pass"], (df, l, reg, bit, out)
    out = Path(os.environ.get("SEULINE_OUT", str(tmp_path)))
    (out / f"gate_l_masks_{name}.json").write_text(json.dumps(report, indent=1))
