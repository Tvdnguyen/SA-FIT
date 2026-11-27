#!/usr/bin/env python3
"""Two tables for the paper.

    python paper_counts.py --acepop-roots <run8 root>[,...] --pair-roots <rtlsfi pair root>[,...] --out <dir>

bit_profile.json / .csv: over the INT8 ACE samples (acepop8, compute-edge stratum) of every map
in the run8 roots, per map and register, the samples, the failing samples, how many samples
fail at each bit, and the failing samples that do not fail at the sign bit (operand bit 7,
accumulator bit 31). VGG's two draws (two roots) pool into one map.

x4_pair.json: over the rtlsfi pair blocks (the exact path on the trials of the two-loop RTL SFI),
per map and in total, the outer samples, trials, RTL failures, RTL failures and output changes on
register-cycles outside the ACE set, and the trials whose RTL and exact verdicts differ.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

NAMES = ("input", "weight", "partial_sum")
WIDTH = (8, 8, 32)


def bit_profile(roots):
    acc = {}
    for root in roots:
        for d in sorted(Path(root).iterdir()):
            files = sorted(glob.glob(str(d / "acepop8" / "L*_b*.npz")))
            if not files:
                continue
            for f in files:
                z = np.load(f)
                fe = z["fail_exact"].astype(np.uint64)
                reg = z["reg"].astype(np.int64)
                for g, nm in enumerate(NAMES):
                    e = acc.setdefault(d.name, {}).setdefault(nm, {"samples": 0, "failing": 0,
                                                                    "failing_without_sign_bit": 0,
                                                                    "per_bit": [0] * WIDTH[g]})
                    x = fe[reg == g]
                    e["samples"] += int(x.size)
                    e["failing"] += int((x != 0).sum())
                    sign = np.uint64(1) << np.uint64(WIDTH[g] - 1)
                    e["failing_without_sign_bit"] += int(((x != 0) & ((x & sign) == 0)).sum())
                    for b in range(WIDTH[g]):
                        e["per_bit"][b] += int(((x >> np.uint64(b)) & np.uint64(1)).sum())
    return acc


def pair_totals(roots):
    keys = ("outer", "trials", "rtl_fail", "exact_fail", "rtl_fail_outside_ace", "rtl_changed_outside_ace",
            "rtl_fail_exact_safe", "exact_fail_rtl_safe", "changed_disagree")
    per, tot = {}, dict.fromkeys(keys, 0)
    for root in roots:
        for d in sorted(Path(root).iterdir()):
            for f in sorted(glob.glob(str(d / "pair" / "L*_b*.json"))):
                r = json.loads(Path(f).read_text())
                m = per.setdefault(d.name, dict.fromkeys(keys, 0))
                m["blocks"] = m.get("blocks", 0) + 1
                for k in keys:
                    m[k] += int(r[k])
                    tot[k] += int(r[k])
    return {"maps": per, "total": tot}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acepop-roots", required=True)
    ap.add_argument("--pair-roots", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bp = bit_profile([r for r in a.acepop_roots.split(",") if r])
    (out / "bit_profile.json").write_text(json.dumps(bp, indent=1))
    rows = ["map,register,samples,failing,failing_without_sign_bit," + ",".join(f"bit{b}" for b in range(32))]
    for mp, regs in bp.items():
        for nm, e in regs.items():
            rows.append(f"{mp},{nm},{e['samples']},{e['failing']},{e['failing_without_sign_bit']},"
                        + ",".join(str(v) for v in e["per_bit"]))
    (out / "bit_profile.csv").write_text("\n".join(rows) + "\n")
    pt = pair_totals([r for r in a.pair_roots.split(",") if r])
    (out / "x4_pair.json").write_text(json.dumps(pt, indent=1))
    print(json.dumps(pt["total"]))
    for mp, regs in bp.items():
        print(mp, json.dumps({nm: [e["samples"], e["failing"], e["failing_without_sign_bit"]] for nm, e in regs.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
