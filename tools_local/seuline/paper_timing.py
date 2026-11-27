#!/usr/bin/env python3
"""One timing table for the framework: Stage 1 (library build) and Stage 2 (exact evaluation), per map.

    python paper_timing.py --stage1 <stage_timing json>[,...] --stage2-roots <time8 root>[,...] --out <dir>

Stage 1: the CPU seconds per dataflow of stage_timing.py (T-map, analytical, schema 4, routing).
Stage 2: for every layer of a map, the timed acepop run8 (ACE samples) and gate8 (load / clear stratum)
on the INT8 judge, projected to a production run on one core:
    setup_run + n_exact * t_run + setup_gate + n_gate * t_gate,  t = (seconds - setup) / samples,
summed over the layers. Writes paper_timing.csv (network, dataflow, stage1_cpu_s, stage2_cpu_s) and .json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def per_layer(d: Path, kind: str) -> dict:
    return {int(json.loads(f.read_text())["layer"]): json.loads(f.read_text())
            for f in sorted((d / kind).glob("L*_b*.json"))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2-roots", required=True)
    ap.add_argument("--n-exact", type=int, default=16500)
    ap.add_argument("--n-gate", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s1 = {}
    for f in a.stage1.split(","):
        r = json.loads(Path(f).read_text())
        s1[r["model"]] = r
    s2 = {}
    for root in a.stage2_roots.split(","):
        for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            run, gate = per_layer(d, "acepop8"), per_layer(d, "acegate8")
            if not run:
                continue
            m, df = d.name.rsplit("_", 1)
            e = s2.setdefault((m, df), {"layers": {}, "seconds": 0.0})
            for l in sorted(set(run) & set(gate)):
                r, g = run[l], gate[l]
                if r.get("f2_judged") or g.get("f2_judged"):
                    raise SystemExit(f"{d} L{l}: timed with the F2 column, not the INT8 judge alone")
                t_run = (r["seconds"] - r["setup_seconds"]) / r["samples"]
                t_gate = (g["seconds"] - g["setup_seconds"]) / g["samples"]
                sec = r["setup_seconds"] + a.n_exact * t_run + g["setup_seconds"] + a.n_gate * t_gate
                e["layers"][l] = {"t_run": t_run, "t_gate": t_gate, "projected_s": sec}
                e["seconds"] += sec
    rows, rep = ["network,dataflow,stage1_cpu_s,stage2_cpu_s,stage2_layers"], []
    for (m, df) in sorted(s2):
        st1 = s1.get(m, {}).get("per_dataflow", {}).get(df)
        rows.append(f"{m},{df},{'' if st1 is None else round(st1, 1)},{round(s2[(m, df)]['seconds'], 1)},"
                    f"{len(s2[(m, df)]['layers'])}")
        rep.append({"network": m, "dataflow": df, "stage1_cpu_s": st1, "stage2_cpu_s": s2[(m, df)]["seconds"],
                    "stage1_stages": {k: v["cpu_seconds"].get(df) for k, v in s1.get(m, {}).get("stages", {}).items()},
                    "stage2_layers": s2[(m, df)]["layers"]})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "paper_timing.csv").write_text("\n".join(rows) + "\n")
    (out / "paper_timing.json").write_text(json.dumps({"n_exact": a.n_exact, "n_gate": a.n_gate, "rows": rep}, indent=1))
    print("\n".join(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
