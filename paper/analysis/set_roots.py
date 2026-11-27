"""Point the sample roots recorded in the acefit summaries to a local copy of the samples.

    tar xzf data/stage2_samples/samples_8x8_sized_accumulator.tgz -C data/stage2_samples
    python paper/analysis/set_roots.py data/fit_8x8 data/stage2_samples/pop

Each root recorded on the cluster, ``.../pop/acepop_<job>``, becomes ``<pop>/acepop_<job>``. The summaries are
rewritten in place; pe_fit.py and pe_crossfit.py read the samples through these roots.
"""
import json
import sys
from pathlib import Path

fit, pop = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
for f in sorted(fit.glob("acefit_w_*/acefit_*_PE8.json")):
    rep = json.loads(f.read_text())
    rep["roots"] = [str(pop / Path(r).name) for r in rep["roots"]]
    missing = [r for r in rep["roots"] if not Path(r).is_dir()]
    if missing:
        raise SystemExit(f"{f}: samples not found: {missing}")
    f.write_text(json.dumps(rep, indent=1))
    print(f, len(rep["roots"]), "roots")
