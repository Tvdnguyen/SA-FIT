"""Accumulator width each layer needs, W = 16 + ceil(log2 n) (accwidth.need_width), and the array width
per (PE, dataflow) as the largest need over every layer of every network. Lines of argv[1]: "model pe tmaps"."""

import sys
from pathlib import Path

from phase1.algorithm2.pass_resolver import PassMap
from phase1.profiling.tmap import TMap
from phase2.seuline.acepop import _tile_len

sys.path.insert(0, str(Path(__file__).parent))
from accwidth import need_width  # noqa: E402

width = {}
for line in open(sys.argv[1]):
    m, pe, root = line.split()
    pe = int(pe)
    for df in ("IS", "OS", "WS"):
        for f in sorted((Path(root) / f"{m}_{df}_PE{pe}x{pe}").glob("L*_*.json.gz")):
            pm = PassMap.from_tmap_meta(TMap.from_json(f).meta, df, pe, pe)
            T = _tile_len(pm)
            w = need_width(df, pe, pe, T)
            print(m, pe, df, f.name[:3], T, w, flush=True)
            width[(pe, df)] = max(width.get((pe, df), 0), w)
with open(sys.argv[2], "w") as fh:
    for (pe, df), w in sorted(width.items()):
        fh.write(f"{pe} {df} {w}\n")
