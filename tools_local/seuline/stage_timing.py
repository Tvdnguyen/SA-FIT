#!/usr/bin/env python3
"""CPU seconds of a library build per stage and dataflow, from Slurm accounting.

    python stage_timing.py --model <m> --stage gate8=<job>:<tasks> --stage analytical=<job>:<tasks> ... --out <json>

A stage's array task i ran line i + 1 of its TASKS file, whose second field is the dataflow. The
CPU seconds of a task are Elapsed x AllocCPUS (the definition of timing_sum.py, the earlier
libbuild_speed1 runs); the nodes are listed so a mixed-node run is visible.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def seconds(t: str) -> float:
    d = 0
    if "-" in t:
        a, t = t.split("-", 1)
        d = int(a)
    parts = [float(x) for x in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return d * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = {"model": a.model, "stages": {}, "per_dataflow": defaultdict(float)}
    for spec in a.stage:
        label, rest = spec.split("=", 1)
        job, tasks = rest.split(":", 1)
        lines = Path(tasks).read_text().splitlines()
        out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", job, "-o", "JobID,State,Elapsed,AllocCPUS,NodeList"],
                             capture_output=True, text=True, check=True).stdout.split("\n")
        per, nodes, states = defaultdict(float), Counter(), Counter()
        for line in filter(None, out):
            jid, st, el, ncpu, node = line.split("|")
            if "_" not in jid or "[" in jid:
                continue
            df = lines[int(jid.split("_")[1])].split()[1]
            per[df] += seconds(el) * int(ncpu)
            states[st.split()[0]] += 1
            nodes[node] += 1
        rep["stages"][label] = {"job": job, "cpu_seconds": dict(per), "states": dict(states), "nodes": dict(nodes)}
        for df, s in per.items():
            rep["per_dataflow"][df] += s
    rep["per_dataflow"] = dict(rep["per_dataflow"])
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
