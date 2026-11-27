"""Software inference floor on one core: one forward of the torch.ao INT8 network and of the float network."""
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def float_net(net):
    if net == "lenet5":
        return nn.Sequential(
            nn.Conv2d(1, 6, 5), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Flatten(), nn.Linear(256, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10))
    return nn.Sequential(
        nn.Conv2d(3, 64, 11, stride=4, padding=5), nn.ReLU(), nn.MaxPool2d(2, 2),
        nn.Conv2d(64, 192, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2, 2),
        nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(),
        nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
        nn.Flatten(), nn.Linear(256, 10))


out = {}
for spec in sys.argv[1:]:
    net, pkg, ck = spec.split(",")
    z = np.load(pkg, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    X = torch.from_numpy(z["images"].astype(np.float32) * float(meta["sa"][0]))
    m = float_net(net)
    st = torch.load(ck, map_location="cpu", weights_only=False)
    st = st.get("state_dict", st) if isinstance(st, dict) else st
    st = st.get("model", st) if isinstance(st, dict) else st
    m.load_state_dict(st)
    m.eval()
    torch.backends.quantized.engine = "fbgemm"
    prep = prepare_fx(float_net(net).eval() if False else m, get_default_qconfig_mapping("fbgemm"), (X[:1],))
    with torch.no_grad():
        prep(X[:512])
    q = convert_fx(prep)
    fl = float_net(net)
    fl.load_state_dict(st)
    fl.eval()
    res = {}
    with torch.no_grad():
        for name, model in (("int8_fbgemm", q), ("float32", fl)):
            for bs, reps in ((1, 4000), (32, 400)):
                c0 = time.process_time()
                for i in range(reps):
                    model(X[i:i + bs])
                c1 = time.process_time()
                res[f"{name}_bs{bs}_ms_per_input"] = 1000 * (c1 - c0) / (reps * bs)
    out[net] = res
    print(net, json.dumps(res), flush=True)
