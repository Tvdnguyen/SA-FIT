"""ENFOR-SA (public code, unedited) on a network of ours, for a timing frame on one core.

Run from the tool's pytorch folder. The adapter only registers a model, a layer-name module, a fault
list and a data source through the tool's own objects; its injection loop, Verilator mesh and logging
are the tool's. The INT8 network is torch.ao FX post-training quantization (fbgemm) of our float
checkpoint, calibrated on inputs of our package; the tool needs torch quantized modules, so its
integer weights differ from those of our chain, not its topology.
"""
import argparse
import json
import os
import random
import sys
import time
import types

import numpy as np

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--net", required=True, choices=["lenet5", "alexnet", "vgg16"])
pre.add_argument("--pkg", required=True)
pre.add_argument("--ckpt", required=True)
pre.add_argument("--faults-per-layer", type=int, default=20000)
pre.add_argument("--result", required=True)
A, rest = pre.parse_known_args()
sys.path.insert(0, os.getcwd())
NAME = {"lenet5": "LeNet5Q", "alexnet": "AlexNetQ", "vgg16": "VGG16Q"}[A.net]
sys.argv = [sys.argv[0], "--model", NAME] + rest

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.ao.quantization import get_default_qconfig_mapping  # noqa: E402
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx  # noqa: E402


def float_net(net):
    if net == "vgg16":
        layers = []
        for stage in [(3, 64, 64), (64, 128, 128), (128, 256, 256, 256), (256, 512, 512, 512), (512, 512, 512, 512)]:
            for cin, cout in zip(stage[:-1], stage[1:]):
                layers += [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU()]
            layers.append(nn.MaxPool2d(2, 2))
        layers += [nn.Flatten(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)]
        return nn.Sequential(*layers)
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


z = np.load(A.pkg, allow_pickle=False)
meta = json.loads(str(z["meta_json"]))
codes = z["images"]
keys = list(z.files)
print("package keys", [k for k in keys if not k.startswith(("w", "b", "golden"))][:20], "images", codes.shape)
X_all = torch.from_numpy(codes.astype(np.float32) * float(meta["sa"][0]))
Y_all = None
for k in ("labels", "y", "image_labels", "label"):
    if k in z.files:
        Y_all = torch.from_numpy(z[k].astype(np.int64))
if Y_all is None:
    Y_all = torch.zeros(len(X_all), dtype=torch.int64)


def builder(weights=None, quantize=True):
    m = float_net(A.net)
    st = torch.load(A.ckpt, map_location="cpu", weights_only=False)
    if isinstance(st, dict) and "state_dict" in st:
        st = st["state_dict"]
    if isinstance(st, dict) and "model" in st:
        st = st["model"]
    m.load_state_dict(st)
    m.eval()
    torch.backends.quantized.engine = "fbgemm"
    prep = prepare_fx(m, get_default_qconfig_mapping("fbgemm"), (X_all[:1],))
    with torch.no_grad():
        prep(X_all[:512])
    return convert_fx(prep)


import src.definitions as defs  # noqa: E402
from src.flist.fl import fl  # noqa: E402  (parses sys.argv, compiles the tile extension)
from src.models import common  # noqa: E402

common.QUANTIZED_MODELS[NAME] = (None, builder)
probe = builder()
conv_names = [n for n, m in probe.named_modules() if isinstance(m, torch.nn.quantized.Conv2d)]
print("conv layers", conv_names)
laymod = types.ModuleType(f"src.models.layers.{NAME}")
laymod.conv_layers_names = dict(enumerate(conv_names))
sys.modules[f"src.models.layers.{NAME}"] = laymod

import src.conv.flattener as flattener  # noqa: E402
import src.flist.fi_target as fit  # noqa: E402
import src.gemmini.gemmini_config as conf  # noqa: E402
import src.utils.dataset_loader as dataloader  # noqa: E402

shapes = {}
hooks = []
mods = dict(probe.named_modules())
for i, n in enumerate(conv_names):
    def cap(i_, n_):
        def f(mod, inp, out):
            shapes[i_] = (tuple(flattener.flatten_weight(mod).shape),
                          tuple(flattener.im2col_quant(mod, inp[0][0:1]).shape))
        return f
    hooks.append(mods[n].register_forward_hook(cap(i, n)))
with torch.no_grad():
    probe(X_all[:1])
for h in hooks:
    h.remove()
print("shapes (weights_flat, im2col)", shapes)

os.makedirs(f"./fault_lists/{NAME}", exist_ok=True)
targets = [conf.SIGNAL["IN_A"], conf.SIGNAL["IN_B"], conf.SIGNAL["OUT_C"]]
print("targets", targets, "DIM", conf.DIM, conf.CONFIG_KEY)
full, tag = [], 0
for i in sorted(shapes):
    sa, sb = shapes[i]
    full += fl.generate_fault_list(i, sa, sb, tag, targets, max_faults=A.faults_per_layer)
    tag += A.faults_per_layer
target = f"./fault_lists/{NAME}/{defs.FAULT_LIST}"
if not os.path.exists(target):
    tmp = f"{NAME}/tmp_{os.getpid()}.csv"
    fl.dump_fault_list(full, tmp)
    os.replace(f"./fault_lists/{tmp}", target)
fit.setup_target = lambda: {"layer": defs.TARGET_LAYER}


def _load(batch_size=64):
    dataloader.dataset = list(range(len(X_all)))
    dataloader.dataset_len = len(X_all)


dataloader.load_dataset_imagenet = _load
dataloader.get_input_batch = lambda idx: (X_all[idx].clone(), Y_all[idx].clone())

from src.models.base_model import BaseModel  # noqa: E402
from src.models.instrumented_model import InstrumentedModel  # noqa: E402
import src.experiment.experiment_sequential as exp_seq  # noqa: E402
import src.utils.utils as u  # noqa: E402

torch.set_num_interop_threads(defs.N_INTER_THREADS)
torch.set_num_threads(defs.N_INTRA_THREADS)
random.seed(defs.SEED)
torch.manual_seed(defs.SEED)
dataloader.load_dataset_imagenet()
model_golden = BaseModel(NAME)
model_faulty = InstrumentedModel(NAME)
experiment = exp_seq.ExperimentSequential(model_faulty=model_faulty, model_golden=model_golden)
input_indices = u.random_indices(size=defs.BATCHES * defs.BATCH_SIZE, max=dataloader.dataset_len - 1)
c0, w0 = time.process_time(), time.time()
critical = experiment.run_experiment(input_indices)
c1, w1 = time.process_time(), time.time()
exp_log = None
upsets = defs.BATCHES * defs.BATCH_SIZE * defs.INJECTIONS
res = {"net": A.net, "tool": "ENFOR-SA", "config": conf.CONFIG_KEY, "layer": defs.TARGET_LAYER, "layer_name": conv_names[defs.TARGET_LAYER],
       "batches": defs.BATCHES, "bsize": defs.BATCH_SIZE, "injections": defs.INJECTIONS, "fault_inputs": upsets,
       "critical_faults_any_input": int(critical), "cpu_s": c1 - c0, "wall_s": w1 - w0,
       "cpu_ms_per_fault_input": 1000 * (c1 - c0) / upsets, "wall_ms_per_fault_input": 1000 * (w1 - w0) / upsets,
       "threads": (defs.N_INTER_THREADS, defs.N_INTRA_THREADS), "shapes": {str(k): v for k, v in shapes.items()}}
os.makedirs(os.path.dirname(A.result), exist_ok=True)
with open(A.result, "w") as f:
    json.dump(res, f, indent=1)
print("RESULT", json.dumps(res))
