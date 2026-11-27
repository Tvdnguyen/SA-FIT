"""Gate of the TMR core of the Monte Carlo campaign: fv_core_tmr against fv_core.

The design under test is fv_core_tmr (fpga_validation/mc/rtl), the board core
whose PEs in HSET are register-TMR (pe_<df>_mfault_tmr), run by the Monte Carlo
testbench tb_fv_mc.v with many passes per simulator run. Each property is
checked per dataflow at the accumulator widths of the campaign (WS and IS 19 and
32 bits, OS 22 and 32) on an 8x8 array, with random non-zero INT8 tiles of
random length 8..64 from fixed seeds, bit-exact:

P1 HSET = 0: fv_core_tmr returns the words of fv_core for the same program,
   passes without upset and with one upset (any PE, register, bit, edge
   1 .. len+R+C-1, copy).
P2 HSET = 5 random PEs, and all 64: an upset in a hardened PE (any register,
   bit, edge, copy 0..2) leaves the words of fault-free fv_core, hence A @ B,
   while the same upsets change some outputs of fv_core.
P3 HSET = the 5 PEs of P2: upsets in the other PEs give the words of fv_core.
P4 in a copy of pe_<df>_mfault_tmr.v the VOTER line of one register reads copy
   j alone: some upset of copy j of that register then changes the output,
   which the unmutated PE masks on the same program. So the vote is what masks
   the upsets of P2, and the injector reaches copy j. Every register and every
   copy is mutated in turn.

"Words" are everything the testbench reads back: for WS and IS the output bus
at every compute edge, of which A @ B is a subset, for OS the accumulators.

HSET reaches the testbench as -P tb_fv_mc.HSET=64'd<mask>, the form fv_mc.py
uses: iverilog 12 gives a sized literal in a -P value its stated width, and P2
with all PEs hardened sets bit 63.

Run on Speed only (iverilog). PHASE1_ROOT points at phase1_fault_library.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MC_ROOT = HERE.parent
FV_ROOT = MC_ROOT.parent
PHASE1_ROOT = Path(os.environ.get("PHASE1_ROOT", FV_ROOT.parent / "phase1_fault_library"))
sys.path.insert(0, str(FV_ROOT / "host"))

import fv_pack as fp  # noqa: E402

PE = 8
NPE = PE * PE
DEPTH = 512
LEN_MIN, LEN_MAX = 8, 64
SEED = 20261030
DFS = ("WS", "IS", "OS")
DF_CODE = {"WS": 0, "IS": 1, "OS": 2}
ACC = {"WS": (19, 32), "IS": (19, 32), "OS": (22, 32)}
CONFIGS = [(df, acc) for df in DFS for acc in ACC[df]]
CONFIG_IDS = [f"{df}-acc{acc}" for df, acc in CONFIGS]
REGS = (fp.REG_INPUT, fp.REG_WEIGHT, fp.REG_PSUM)
COPIES = (0, 1, 2)
N_HARD = 5
N_P1, N_P2, N_P3, N_P4 = 200, 200, 200, 60

# The voted value of each register in pe_<df>_mfault_tmr.v, in REGS order.
VOTED = {"WS": ("a_q", "w_q", "psum_q"), "IS": ("in_q", "w_q", "psum_q"), "OS": ("a_q", "b_q", "psum_q")}

PE_DIR = PHASE1_ROOT / "rtl" / "pe"
PLAIN_SRC = [PE_DIR / "pe_mul_exact.v", PE_DIR / "pe_ws_mfault.v", PE_DIR / "pe_is_mfault.v",
             PE_DIR / "pe_os_mfault.v", FV_ROOT / "rtl" / "fv_array.v", FV_ROOT / "rtl" / "fv_core.v"]
TMR_DIR = MC_ROOT / "rtl"
TB = MC_ROOT / "tb_fv_mc.v"

_BINS: dict[tuple, Path] = {}


# ---------------------------------------------------------------- stimulus

def _rng(*key: int) -> np.random.Generator:
    return np.random.default_rng([SEED, *key])


def _width(reg: int, acc: int) -> int:
    return acc if reg == fp.REG_PSUM else 8


def _int8(shape, rng: np.random.Generator) -> np.ndarray:
    """Random INT8 without zeros: a zero operand would hide a flipped partner in its product."""
    v = rng.integers(-128, 128, size=shape)
    while (v == 0).any():
        z = v == 0
        v[z] = rng.integers(-128, 128, size=int(z.sum()))
    return v.astype(np.int8)


def _tile(df: str, length: int, rng: np.random.Generator):
    """(A, B) of one pass in the layout of fv_pack; A @ B is the output tile."""
    a_shape, b_shape = {"WS": ((length, PE), (PE, PE)), "IS": ((PE, PE), (PE, length)),
                        "OS": ((PE, length), (length, PE))}[df]
    return _int8(a_shape, rng), _int8(b_shape, rng)


def _edge(rng: np.random.Generator, length: int) -> int:
    """Injectable edge 1 .. len+R+C-1 (1 = load or clear edge), the two ends drawn often."""
    last = fp.n_compute(PE, PE, length) + 1
    u = rng.random()
    if u < 0.1:
        return 1
    if u < 0.2:
        return last
    return int(rng.integers(1, last + 1))


def _passes(df: str, acc: int, n: int, rng: np.random.Generator, pes, regs=REGS, copies=COPIES,
            clean_every_other: bool = False):
    """n passes (A, B, upset or None, copy), each upset in a PE of ``pes`` (index r*PE + c)."""
    out = []
    for i in range(n):
        A, B = _tile(df, int(rng.integers(LEN_MIN, LEN_MAX + 1)), rng)
        if clean_every_other and i % 2 == 0:
            out.append((A, B, None, 0))
            continue
        q = int(pes[int(rng.integers(0, len(pes)))])
        reg = int(regs[int(rng.integers(0, len(regs)))])
        up = fp.Upset(pe_r=q // PE, pe_c=q % PE, reg=reg, bit=int(rng.integers(0, _width(reg, acc))),
                      cycle=_edge(rng, fp.tile_length(df, A, B)))
        out.append((A, B, up, int(copies[int(rng.integers(0, len(copies)))])))
    return out


def _clean(passes):
    return [(A, B, None, 0) for A, B, _, _ in passes]


def _inner(q: int) -> bool:
    """Off the last row and column: the PE forwards its streamed operands to a neighbour."""
    return q // PE < PE - 1 and q % PE < PE - 1


def _hard_pes(df: str) -> list[int]:
    """HSET of P2-P4: N_HARD distinct PEs from a fixed seed, at least one of them inner (P4)."""
    rng = _rng(7, DF_CODE[df])
    while True:
        pes = sorted(int(q) for q in rng.choice(NPE, size=N_HARD, replace=False))
        if any(_inner(q) for q in pes):
            return pes


def _mask(pes) -> int:
    return sum(1 << int(q) for q in pes)


def _hset_literal(mask: int) -> str:
    return f"{NPE}'d{mask}"


# ---------------------------------------------------------------- simulation

def _compile_cmd(df: str, acc: int, sim: Path, tmr: bool, hset: int = 0,
                 mutant: Path | None = None) -> list[str]:
    cmd = ["iverilog", "-g2012", "-o", str(sim), "-s", "tb_fv_mc",
           "-P", f"tb_fv_mc.DF={DF_CODE[df]}", "-P", f"tb_fv_mc.PE_ROWS={PE}", "-P", f"tb_fv_mc.PE_COLS={PE}",
           "-P", f"tb_fv_mc.DEPTH={DEPTH}", "-P", f"tb_fv_mc.ACC_BITS={acc}"]
    src = list(PLAIN_SRC)
    if tmr:
        pe_tmr = {d: TMR_DIR / f"pe_{d.lower()}_mfault_tmr.v" for d in DFS}
        if mutant is not None:
            pe_tmr[df] = mutant
        src += [pe_tmr[d] for d in DFS] + [TMR_DIR / "fv_array_tmr.v", TMR_DIR / "fv_core_tmr.v"]
        cmd += ["-DTMR", "-P", f"tb_fv_mc.HSET={_hset_literal(hset)}"]
    return cmd + [str(s) for s in [*src, TB]]


def _compile(df: str, acc: int, root: Path, tmr: bool, hset: int = 0, mutant: Path | None = None) -> Path:
    key = (df, acc, tmr, hset, mutant)
    if key not in _BINS:
        out = root / f"bin{len(_BINS)}_{df}_{acc}_{'tmr' if tmr else 'plain'}"
        out.mkdir(parents=True, exist_ok=True)
        cmd = _compile_cmd(df, acc, out / "sim", tmr, hset, mutant)
        (out / "cmd.txt").write_text(" ".join(cmd) + "\n")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, "iverilog failed:\n" + " ".join(cmd) + "\n" + proc.stdout + proc.stderr
        _BINS[key] = out / "sim"
    return _BINS[key]


def _program(df: str, passes) -> str:
    """Program of tb_fv_mc: per pass the header 'len inj_en inj_cycle inj_pe inj_reg inj_bit
    inj_copy nstat lanes L', the stationary words, then the streamed words lane-major; all hex."""
    parts = []
    for A, B, up, copy in passes:
        length = fp.tile_length(df, A, B)
        if up is None:
            inj = (0, 0, 0, 0, 0, 0)
        else:
            inj = (1, up.cycle, up.pe_r | (up.pe_c << 8), up.reg, up.bit, copy)
        st = fp.stationary_words(df, A, B)
        sw = fp.stream_words(df, A, B, PE, PE)
        head = (length, *inj, len(st), sw.shape[0], fp.n_compute(PE, PE, length))
        parts.append(" ".join(f"{int(v):x}" for v in head) + "\n")
        parts += [f"{int(x):x}\n" for x in st]
        parts += [f"{int(x):x}\n" for x in sw.ravel()]
    return "".join(parts)


def _run(sim: Path, df: str, passes, work: Path):
    """(read-back words, output tile) of every pass, from one simulator run."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "prog.txt").write_text(_program(df, passes))
    out = work / "fv_out.txt"
    out.unlink(missing_ok=True)
    proc = subprocess.run(["vvp", "-n", str(sim), "+PROG=prog.txt"], cwd=work, capture_output=True,
                          text=True, timeout=3600)
    log = proc.stdout[-3000:] + proc.stderr[-3000:]
    done = re.search(r"FV_DONE runs=(\d+)", proc.stdout)
    assert proc.returncode == 0 and done is not None and int(done.group(1)) == len(passes), log
    assert "ERROR" not in proc.stdout, log
    words = np.array([int(x, 16) for x in out.read_text().split()], dtype=np.uint32)
    sizes = [len(fp.output_addresses(df, PE, PE, fp.tile_length(df, A, B))) for A, B, _, _ in passes]
    assert len(words) == sum(sizes), f"{len(words)} words read back, {sum(sizes)} expected"
    res, at = [], 0
    for (A, B, _, _), n in zip(passes, sizes):
        w = words[at:at + n]
        res.append((w, fp.unpack_output(df, w, PE, PE, fp.tile_length(df, A, B))))
        at += n
    return res


# ---------------------------------------------------------------- comparison

def _gemm(A: np.ndarray, B: np.ndarray, acc: int) -> np.ndarray:
    C = A.astype(np.int64) @ B.astype(np.int64)
    lim = 1 << (acc - 1)
    assert -lim <= C.min() and C.max() < lim, f"a tile overflows the {acc}-bit accumulator"
    return C.astype(np.int32)


def _diff(ref: np.ndarray, got: np.ndarray) -> str:
    idx = np.argwhere(ref != got)
    if idx.size == 0:
        return "equal"
    first = tuple(int(i) for i in idx[0])
    return f"first divergence at {first}: {ref[first]} vs {got[first]}; {len(idx)} differ"


def _what(df: str, acc: int, k: int, p) -> str:
    A, B, up, copy = p
    return f"{df} acc={acc} pass {k} len={fp.tile_length(df, A, B)} upset={up} copy={copy}"


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("mc_tmr")


# ---------------------------------------------------------------- P1

@pytest.mark.parametrize("df,acc", CONFIGS, ids=CONFIG_IDS)
def test_p1_hset0_is_the_plain_core(df, acc, root, tmp_path):
    passes = _passes(df, acc, N_P1, _rng(1, DF_CODE[df], acc), range(NPE), clean_every_other=True)
    plain = _run(_compile(df, acc, root, tmr=False), df, passes, tmp_path / "plain")
    tmr = _run(_compile(df, acc, root, tmr=True, hset=0), df, passes, tmp_path / "tmr")
    changed = 0
    for k, (p, (pw, pt), (tw, _)) in enumerate(zip(passes, plain, tmr)):
        assert np.array_equal(pw, tw), "words, " + _what(df, acc, k, p) + ": " + _diff(pw, tw)
        ref = _gemm(p[0], p[1], acc)
        if p[2] is None:
            assert np.array_equal(ref, pt), "fv_core without upset, " + _what(df, acc, k, p) + ": " + _diff(ref, pt)
        else:
            changed += int(not np.array_equal(ref, pt))
    assert changed > 0, f"{df} acc={acc}: no upset changed the output of fv_core; the gate would not see a dead injector"


# ---------------------------------------------------------------- P2

@pytest.mark.parametrize("df,acc", CONFIGS, ids=CONFIG_IDS)
@pytest.mark.parametrize("which", ["five", "all"])
def test_p2_upsets_in_hardened_pes_are_masked(df, acc, which, root, tmp_path):
    pes = _hard_pes(df) if which == "five" else list(range(NPE))
    passes = _passes(df, acc, N_P2, _rng(2, DF_CODE[df], acc, len(pes)), pes)
    tmr = _run(_compile(df, acc, root, tmr=True, hset=_mask(pes)), df, passes, tmp_path / "tmr")
    gold = _run(_compile(df, acc, root, tmr=False), df, _clean(passes), tmp_path / "gold")
    plain = _run(_compile(df, acc, root, tmr=False), df, passes, tmp_path / "plain")
    changed = 0
    for k, (p, (tw, tt), (gw, gt), (_, pt)) in enumerate(zip(passes, tmr, gold, plain)):
        ref = _gemm(p[0], p[1], acc)
        assert np.array_equal(ref, gt), "fault-free fv_core, " + _what(df, acc, k, p) + ": " + _diff(ref, gt)
        assert np.array_equal(ref, tt), _what(df, acc, k, p) + ": " + _diff(ref, tt)
        assert np.array_equal(gw, tw), "words, " + _what(df, acc, k, p) + ": " + _diff(gw, tw)
        changed += int(not np.array_equal(ref, pt))
    assert changed > 0, (f"{df} acc={acc} HSET={pes}: no upset changed the output of fv_core; "
                         "P2 would hold without TMR")


# ---------------------------------------------------------------- P3

@pytest.mark.parametrize("df,acc", CONFIGS, ids=CONFIG_IDS)
def test_p3_upsets_in_plain_pes_match_the_plain_core(df, acc, root, tmp_path):
    hard = _hard_pes(df)
    soft = [q for q in range(NPE) if q not in hard]
    passes = _passes(df, acc, N_P3, _rng(3, DF_CODE[df], acc), soft)
    tmr = _run(_compile(df, acc, root, tmr=True, hset=_mask(hard)), df, passes, tmp_path / "tmr")
    plain = _run(_compile(df, acc, root, tmr=False), df, passes, tmp_path / "plain")
    changed = 0
    for k, (p, (tw, tt), (pw, pt)) in enumerate(zip(passes, tmr, plain)):
        assert np.array_equal(pt, tt), _what(df, acc, k, p) + ": " + _diff(pt, tt)
        assert np.array_equal(pw, tw), "words, " + _what(df, acc, k, p) + ": " + _diff(pw, tw)
        changed += int(not np.array_equal(_gemm(p[0], p[1], acc), pt))
    assert changed > 0, f"{df} acc={acc}: no upset outside HSET={hard} changed the output; P3 would hold vacuously"


# ---------------------------------------------------------------- P4

VOTER_LINE = re.compile(
    r"^(?P<lhs>\s*assign\s+(?P<name>\w+)\s*=\s*)"
    r"\(\s*(?P<c0>\w+)\s*&\s*(?P<c1>\w+)\s*\)\s*\|\s*"
    r"\(\s*(?P<d1>\w+)\s*&\s*(?P<c2>\w+)\s*\)\s*\|\s*"
    r"\(\s*(?P<d0>\w+)\s*&\s*(?P<d2>\w+)\s*\)\s*;\s*//\s*VOTER\s*$")


def _voters(text: str):
    return [(i, m) for i, line in enumerate(text.splitlines()) if (m := VOTER_LINE.match(line))]


def _mutate(text: str, name: str, j: int) -> str:
    """The VOTER line that assigns ``name`` replaced by a read of copy j alone."""
    voters = _voters(text)
    assert len(voters) == 3, f"{len(voters)} VOTER lines, three expected"
    hits = [(i, m) for i, m in voters if m["name"] == name]
    assert len(hits) == 1, f"no single VOTER line assigns {name}"
    i, m = hits[0]
    copies = (m["c0"], m["c1"], m["c2"])
    assert (m["d0"], m["d1"], m["d2"]) == copies, f"the VOTER line of {name} is not a majority of three copies"
    lines = text.splitlines(keepends=True)
    lines[i] = f"{m['lhs']}{copies[j]};  // mutated: copy {j} alone\n"
    out = "".join(lines)
    assert len(_voters(out)) == 2
    return out


@pytest.mark.parametrize("df,acc", CONFIGS, ids=CONFIG_IDS)
@pytest.mark.parametrize("reg", REGS, ids=("input", "weight", "psum"))
@pytest.mark.parametrize("j", COPIES, ids=("copy0", "copy1", "copy2"))
def test_p4_a_voter_reading_one_copy_is_caught(df, acc, reg, j, root, tmp_path):
    src = TMR_DIR / f"pe_{df.lower()}_mfault_tmr.v"
    mutant = tmp_path / src.name
    mutant.write_text(_mutate(src.read_text(), VOTED[df][reg], j))
    hard = _hard_pes(df)
    # An upset in a forwarded register of an edge PE can leave the array unseen.
    inner = [q for q in hard if _inner(q)]
    passes = _passes(df, acc, N_P4, _rng(4, DF_CODE[df], acc, reg, j), inner, regs=(reg,), copies=(j,))
    good = _run(_compile(df, acc, root, tmr=True, hset=_mask(hard)), df, passes, tmp_path / "good")
    bad = _run(_compile(df, acc, root, tmr=True, hset=_mask(hard), mutant=mutant), df, passes, tmp_path / "bad")
    caught = 0
    for k, (p, (_, gt), (_, bt)) in enumerate(zip(passes, good, bad)):
        ref = _gemm(p[0], p[1], acc)
        assert np.array_equal(ref, gt), "unmutated, " + _what(df, acc, k, p) + ": " + _diff(ref, gt)
        caught += int(not np.array_equal(ref, bt))
    assert caught > 0, (f"{df} acc={acc}: with {VOTED[df][reg]} reading copy {j} alone, none of {len(passes)} "
                        f"upsets of copy {j} changed the output; the gate would not see a missing voter")
