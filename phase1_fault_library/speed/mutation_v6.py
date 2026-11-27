"""V6 — mutation testing of the SEU injector (SEU-INJ-SPEC-2.1 §VI.1, M1-M5).

A green test suite proves the tests pass, not that they would catch the bug they
exist for. This driver deliberately re-introduces each known failure mode into a
COPY of the RTL in a scratch directory (never the project tree), re-runs the
gates, and requires every mutation to be caught by at least one of them.

M1 is the exact 2026-06-21 regression -- the SET idiom -- so a green V6 is the
evidence that the reversal cannot silently happen a third time.

    python speed/mutation_v6.py [--keep] [--only M1,M3]

Exit 0 iff every mutation is caught. Prints, per mutation, which gates failed;
a mutation that leaves every gate green is reported as an ESCAPE and fails the
run, because it means the corresponding requirement is unverified.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PHASE1 = Path(__file__).resolve().parents[1]

# The gates that must notice a broken injector. Kept small and fast: the
# analytical-vs-RTL sweep (Gate 11) takes ~30 min and its coverage of the
# mutations is already implied by V3.
GATES = [
    "tests/test_gate_v1v2_seu_readback.py",
    "tests/test_gate_v3_temporal_decay.py",
    "tests/test_gate9_pe_faulty.py",
    "tests/test_gate10_spatial_mapping.py",
]


@dataclass(frozen=True)
class Mutation:
    id: str
    file: str
    description: str
    old: str
    new: str
    expect_caught_by: str          # human-readable: which gate SHOULD catch it


MUTATIONS = [
    Mutation(
        id="M1",
        file="rtl/pe/pe_ws_faulty.v",
        description="SET regression: hold the stored weight golden again "
                    "(the exact 2026-06-21 bug)",
        old="w_reg    <= w_reg ^ mask_w;",
        new="w_reg    <= w_reg;",
        expect_caught_by="V1 (read-back golden at tau+1) and V3 (support "
                         "collapses to a single cell)",
    ),
    Mutation(
        id="M2",
        file="rtl/pe/pe_ws_faulty.v",
        description="forced restore: a shadow copy puts the golden weight back "
                    "one cycle after the strike",
        old="w_reg    <= w_reg ^ mask_w;",
        new="w_reg    <= inject_fired ? w_shadow : (w_reg ^ mask_w);",
        expect_caught_by="V2 (corruption ends before the restoring load)",
    ),
    Mutation(
        id="M3",
        file="rtl/pe/pe_ws_faulty.v",
        description="variant mismatch: the strike-cycle MAC reads the clean "
                    "weight (Variant B in the RTL, Variant A in routing.py)",
        old="$signed(a_in) * $signed(w_eff) + $signed(psum_in);",
        new="$signed(a_in) * $signed(w_reg) + $signed(psum_in);",
        expect_caught_by="V3 (support is short by the head cell m_tau)",
    ),
    Mutation(
        id="M4",
        file="rtl/pe/pe_ws_faulty.v",
        description="enable leak: inject_enable dropped from the guard",
        old="wire inject_now = inject_enable\n                   && (cycle_idx == inject_cycle)",
        new="wire inject_now = (cycle_idx == inject_cycle)",
        expect_caught_by="V5 (behaviour differs with injection disabled)",
    ),
    Mutation(
        id="M5",
        file="rtl/pe/pe_ws_faulty.v",
        description="persist past the load: the restoring write is skipped "
                    "once the register is corrupted",
        old="        end else if (w_load) begin",
        new="        end else if (w_load && !inject_fired) begin",
        expect_caught_by="V2 (corruption survives the restoring load)",
    ),
]

# M2 and M5 need a latch recording that a strike happened; M2 also needs the
# pre-strike value. Injected only for those mutations so the others stay minimal.
_SHADOW_DECL = """
    reg signed [IN_BITS-1:0] w_shadow;
    reg                      inject_fired;
    always @(posedge clk) begin
        if (rst) begin
            inject_fired <= 1'b0;
            w_shadow     <= {IN_BITS{1'b0}};
        end else begin
            if (inject_now && inject_register == REG_WEIGHT) begin
                w_shadow     <= w_reg;
                inject_fired <= 1'b1;
            end
        end
    end
"""


def _apply(src_root: Path, mut: Mutation) -> None:
    path = src_root / mut.file
    text = path.read_text()
    if mut.old not in text:
        raise SystemExit(
            f"{mut.id}: anchor text not found in {mut.file} — the RTL moved and "
            f"this mutation no longer describes a real failure mode:\n{mut.old}"
        )
    text = text.replace(mut.old, mut.new, 1)
    if mut.id in ("M2", "M5"):
        text = re.sub(r"(\n\s*always @\(posedge clk\) begin)",
                      _SHADOW_DECL + r"\1", text, count=1)
    path.write_text(text)


def _run_gates(root: Path) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *GATES, "-q", "--no-header", "-p",
         "no:cacheprovider"],
        cwd=root, capture_output=True, text=True, timeout=3600,
    )
    return proc.returncode == 0, proc.stdout[-4000:]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mutation_v6")
    ap.add_argument("--only", default=None,
                    help="comma list of mutation ids, e.g. M1,M3")
    ap.add_argument("--keep", action="store_true",
                    help="keep the scratch trees for inspection")
    args = ap.parse_args(argv)

    wanted = set(args.only.split(",")) if args.only else None
    muts = [m for m in MUTATIONS if wanted is None or m.id in wanted]

    scratch = Path(tempfile.mkdtemp(prefix="v6_mutation_"))
    print(f"scratch: {scratch}\nproject tree is NOT modified\n")

    # Baseline: the gates must be green before a mutation means anything.
    base = scratch / "baseline"
    shutil.copytree(PHASE1, base, symlinks=True,
                    ignore=shutil.ignore_patterns("runs", "tmp_workers",
                                                  "__pycache__", ".git"))
    ok, out = _run_gates(base)
    print(f"[baseline] gates {'GREEN' if ok else 'RED'}")
    if not ok:
        print(out)
        print("\nBaseline is red — fix the gates before mutation testing; a "
              "mutation cannot be shown to be caught by an already-failing gate.")
        return 2

    escapes = []
    for mut in muts:
        work = scratch / mut.id
        shutil.copytree(base, work, symlinks=True)
        _apply(work, mut)
        caught, out = _run_gates(work)
        caught = not caught          # gates FAILING == mutation caught
        status = "CAUGHT" if caught else "*** ESCAPED ***"
        print(f"[{mut.id}] {status:16s} {mut.description}")
        print(f"        expected catcher: {mut.expect_caught_by}")
        if caught:
            failed = sorted(set(re.findall(r"FAILED (\S+?)::", out)))
            print(f"        failing gates: {', '.join(failed) or '(see log)'}")
        else:
            escapes.append(mut.id)
            print("        NO gate noticed this mutation — the requirement it "
                  "breaks is unverified.")
        print()

    if not args.keep:
        shutil.rmtree(scratch, ignore_errors=True)

    if escapes:
        print(f"[FAIL] V6: {len(escapes)} mutation(s) escaped: "
              f"{', '.join(escapes)}")
        return 1
    print(f"[OK] V6 — all {len(muts)} mutations caught.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
