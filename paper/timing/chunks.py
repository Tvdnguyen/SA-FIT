"""Streamed-chunk length per layer of a map, as the framework's PassMap has it, for packages exported at 8x8 only."""
import json
import sys
from pathlib import Path
from phase1.algorithm2.pass_resolver import PassMap
from phase1.profiling.tmap import TMap
out = {}
for spec in sys.argv[2:]:
    net, pe, df, root = spec.split(",")
    pe = int(pe)
    d = Path(root) / f"{net}_{df}_PE{pe}x{pe}"
    ch = []
    for f in sorted(d.glob("L*.json.gz")):
        t = TMap.from_json(f)
        pm = PassMap.from_tmap_meta(t.meta, df, pe, pe)
        ch.append(int({"WS": pm.m_chunk_size, "IS": pm.n_chunk_size, "OS": pm.k_chunk_size}[df]))
    out[f"{net}_{pe}_{df}"] = ch
    print(net, pe, df, ch, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
