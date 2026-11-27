import json
import sys
import numpy as np
for p in sys.argv[1:]:
    z = np.load(p, allow_pickle=False)
    m = json.loads(str(z["meta_json"]))
    d = m["dataflows"]
    print(p.split("/")[-1], "pe keys", list(d.keys()), {k: {df: {a: b for a, b in v.items() if a != "passes"} for df, v in d[k].items()} for k in list(d.keys())[:3]})
