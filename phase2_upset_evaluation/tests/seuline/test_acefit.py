"""acefit / aceschedule on synthetic ACE samples with a hand-computed answer.

Each test names the wrong implementation it catches.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools_local" / "seuline"))
import acefit  # noqa: E402


def test_clopper_pearson_known_values():
    # Wrong: a normal approximation, or the two tails swapped.
    lo, hi = acefit.clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** 0.1, abs=1e-9)
    lo, hi = acefit.clopper_pearson(5, 10)
    assert lo == pytest.approx(0.187086, abs=1e-6) and hi == pytest.approx(0.812914, abs=1e-6)
    lo, hi = acefit.clopper_pearson(10, 10)
    assert lo == pytest.approx(0.025 ** 0.1, abs=1e-9) and hi == 1.0


def _block(path: Path, reg, fails, lib, n_ace):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(reg)
    np.savez_compressed(path, reg=np.array(reg, np.int8), lib=np.array(lib, bool),
                        fail_exact=np.array(fails, np.uint32), any_nfail=np.zeros(n, np.int32),
                        n_ace_per_register=np.array(n_ace, np.int64))


def _gate(path: Path, fails, n_gate, held=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, fail_exact=np.array(fails, np.uint32), n_gate=n_gate, held_register=held)


@pytest.fixture
def two_roots(tmp_path, monkeypatch):
    # L0 (a conv layer, 8 GEMM rows): split over two roots. L1 (an FC layer, one row).
    a, b = tmp_path / "rootA", tmp_path / "rootB"
    _block(a / "m_IS/acepop/L00_b000.npz", [0, 1], [0, 0b1], [1, 1], [100, 50, 10])
    _block(b / "m_IS/acepop/L00_b000.npz", [0, 2, 2], [0b11, 0b1111, 0], [0, 1, 0], [100, 50, 10])
    _block(a / "m_IS/acepop/L01_b000.npz", [0, 1, 2], [0, 0b1, 0b1], [1, 1, 1], [20, 0, 20])
    _gate(a / "m_IS/acegate/L00_b000.npz", [0b1], 40)
    _gate(b / "m_IS/acegate/L00_b000.npz", [0], 40)
    _gate(a / "m_IS/acegate/L01_b000.npz", [0], 10)
    meta = {0: {"cycles": 600, "tiles": 6, "gemm_M": 64, "gemm_N": 8},
            1: {"cycles": 400, "tiles": 2, "gemm_M": 1, "gemm_N": 10}}
    monkeypatch.setattr(acefit, "tmap_meta", lambda root, mp, R, l: meta[l])
    out = tmp_path / "out"
    acefit.main(["--model", "m", "--dfs", "IS", "--pe", "8", "--roots", f"{a},{b}", "--tmap-root", "-",
                 "--boot", "200", "--out", str(out)])
    return out


def test_post_stratified_fit_and_pooling(two_roots):
    # Wrong: one root only, the unstratified mean, N_ace over the layer's own cycles, or a failing-bit count
    # that ignores bits above 0.
    rep = json.loads((two_roots / "acefit_m_IS_PE8.json").read_text())
    l0, l1 = rep["layers"]
    assert l0["samples"] == 5 and rep["n_run"] == 1000
    # input: k = 0, 2 -> 1; weight: k = 1 -> 1; psum: k = 4, 0 -> 2; gate (held input): k = 1, 0 -> 0.5
    assert l0["fit_rel"] == pytest.approx(100 / 1000 * 1 + 50 / 1000 * 1 + 10 / 1000 * 2 + 40 / 1000 * 0.5)
    assert l0["registers"]["input"]["fit_rel"] == pytest.approx(0.1 + 0.02)
    assert l1["fit_rel"] == pytest.approx(20 / 1000 * 0 + 20 / 1000 * 1)
    assert rep["fit_rel_total"] == pytest.approx(0.19 + 0.02)
    assert l0["ace_bitcycles"] == 100 * 8 + 50 * 8 + 10 * 32 + 40 * 8
    lo, hi = l0["fit_rel_ci95"]
    assert lo <= l0["fit_rel"] <= hi


def test_empty_register_stratum_refused(tmp_path, monkeypatch):
    # Wrong: an ACE register population with no sample contributes zero instead of being refused.
    _block(tmp_path / "r/m_IS/acepop/L00_b000.npz", [0, 0], [0, 1], [1, 1], [10, 5, 0])
    monkeypatch.setattr(acefit, "tmap_meta", lambda *a: {"cycles": 10, "tiles": 1, "gemm_M": 8, "gemm_N": 8})
    with pytest.raises(ValueError, match="no sample"):
        acefit.main(["--model", "m", "--dfs", "IS", "--roots", str(tmp_path / "r"), "--tmap-root", "-",
                     "--boot", "10", "--out", str(tmp_path / "o")])


def test_second_judge_column(tmp_path, monkeypatch):
    # Wrong: the F2 column computed from the INT8 verdicts, its gate stratum dropped, or a disagreement counted
    # on samples instead of bits.
    p = tmp_path / "r/m_IS/acepop8/L00_b000.npz"
    p.parent.mkdir(parents=True)
    np.savez_compressed(p, reg=np.array([0, 2], np.int8), lib=np.ones(2, bool), fail_exact=np.array([0b11, 0], np.uint32),
                        fail_f2=np.array([0b1, 0b1], np.uint32), any_nfail=np.zeros(2, np.int32),
                        n_ace_per_register=np.array([100, 0, 50], np.int64))
    g = tmp_path / "r/m_IS/acegate8/L00_b000.npz"
    g.parent.mkdir(parents=True)
    np.savez_compressed(g, fail_exact=np.array([0], np.uint32), fail_f2=np.array([0b100], np.uint32), n_gate=10,
                        held_register=0)
    monkeypatch.setattr(acefit, "tmap_meta", lambda *a: {"cycles": 1000, "tiles": 1, "gemm_M": 8, "gemm_N": 8})
    acefit.main(["--model", "m", "--dfs", "IS", "--roots", str(tmp_path / "r"), "--tmap-root", "-", "--boot", "10",
                 "--pop-dir", "acepop8", "--gate-dir", "acegate8", "--out", str(tmp_path / "o")])
    import json as _j
    r = _j.loads((tmp_path / "o/acefit_m_IS_PE8.json").read_text())["layers"][0]
    assert r["fit_rel"] == pytest.approx(100 / 1000 * 2)
    s = r["second_judge"]
    assert s["fit_rel"] == pytest.approx(100 / 1000 * 1 + 50 / 1000 * 1 + 10 / 1000 * 1)
    assert (s["bits_int8_only"], s["bits_f2_only"], s["samples_disagree"]) == (1, 1, 2)
    assert (s["gate_bits_int8_only"], s["gate_bits_f2_only"]) == (0, 1)
    assert (tmp_path / "o/judge_compare_m_PE8.csv").exists()


def test_missing_gate_stratum_refused(tmp_path, monkeypatch):
    # Wrong: a layer without its load / clear-cycle stratum reported as complete.
    _block(tmp_path / "r/m_IS/acepop/L00_b000.npz", [0, 1, 2], [0, 1, 1], [1, 1, 1], [10, 5, 5])
    monkeypatch.setattr(acefit, "tmap_meta", lambda *a: {"cycles": 10, "tiles": 1, "gemm_M": 8, "gemm_N": 8})
    args = ["--model", "m", "--dfs", "IS", "--roots", str(tmp_path / "r"), "--tmap-root", "-", "--boot", "10"]
    with pytest.raises(ValueError, match="load / clear"):
        acefit.main(args + ["--out", str(tmp_path / "o")])
    assert acefit.main(args + ["--allow-no-gate", "--out", str(tmp_path / "o2")]) == 0


def test_schedule_levels_and_budget(two_roots, monkeypatch):
    # Wrong: level 2 offered to a layer that uses all rows, a one-row layer left with a residual, or a budget
    # that buys a layer costing more than it.
    import aceschedule

    monkeypatch.setattr(sys, "argv", ["aceschedule", "--acefit", str(two_roots / "acefit_m_IS_PE8.json"),
                                      "--out", str(two_roots / "s")])
    assert aceschedule.main() == 0
    rep = json.loads((two_roots / "s/aceschedule_m_IS_PE8.json").read_text())
    t0, t1 = rep["layers"]
    assert not t0["rung2_available"] and t1["rung2_available"] and t1["rows_used"] == [0]
    assert rep["level2_only"]["added_cycles"] == 2
    assert rep["level2_only"]["removal"] == pytest.approx(0.02 / 0.21)
    fw = {r["budget_pct"]: r for r in rep["at_budget"]["framework"]}
    assert fw[25]["level1_layers"] == [] and fw[75]["level1_layers"] == [0]
    assert fw[75]["removal"] == pytest.approx(1.0)
