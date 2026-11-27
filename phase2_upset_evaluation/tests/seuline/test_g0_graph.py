"""Gate G0: the program of ``seuline.graph`` computes the network after the target layer.

Each test names the wrong implementation it catches. The reference is the split
of the network at the target layer (``layer_data.split_layer``: a Sequential
slice, or the substitution split of a residual model), run in float64 on the
same inputs.
"""

from __future__ import annotations

import copy
import importlib
import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from phase2.layer_data import split_layer
from phase2.model_io import load_model
from phase2.seuline.graph import AFFINE, INPUT, PIECEWISE, build_program, gemm_names

MODELS = {
    "lenet5": ("phase2.models.lenet5_float:LeNet5Float", (1, 28, 28), "LeNet5Float_mnist.pt"),
    "traffic_sign_net": ("phase2.models.traffic_sign_net_float:TrafficSignNetFloat", (3, 32, 32),
                         "TrafficSignNetFloat_gtsrb.pt"),
    "small_resnet": ("phase2.models.small_resnet_float:SmallResNetFloatModule", (3, 32, 32),
                     "SmallResNetFloat_cifar10.pt"),
    "cifar_wide_kw": ("phase2.models.cifar_wide_kw_float:CifarWideKWFloat", (3, 32, 32),
                      "CifarWideKWFloat_oval21.pt"),
    "cifar_base_kw": ("phase2.models.cifar_base_kw_float:CifarBaseKWFloat", (3, 32, 32),
                      "CifarBaseKWFloat_oval21.pt"),
    "cifar_deep_kw": ("phase2.models.cifar_deep_kw_float:CifarDeepKWFloat", (3, 32, 32),
                      "CifarDeepKWFloat_oval21.pt"),
    "cifar_colt": ("phase2.models.cifar_colt_float:CifarColtFloat", (3, 32, 32),
                   "CifarColtFloat_cifar2020.pt"),
    "resnet8": ("phase2.models.resnet8_float:ResNet8Float", (3, 32, 32), "ResNet8Float_cifar10.pt"),
    "alexnet": ("phase2.models.alexnet_float:AlexNetFloat", (3, 32, 32), "AlexNetFloat_cifar10.pt"),
    "kws_cnn": ("phase2.models.kws_cnn_float:KWSCNNFloat", (1, 49, 10), "KWSCNNFloat_speech_commands.pt"),
    "vgg16": ("phase2.models.vgg16_float:VGG16Float", (3, 32, 32), "VGG16Float_cifar10.pt"),
}
CKPTS = Path(os.environ.get("SEULINE_MAIN", "/nonexistent")) / "ckpts"


def _build(name: str, ckpt: bool):
    spec, shape, fname = MODELS[name]
    if ckpt:
        path = CKPTS / fname
        if not path.exists():
            pytest.skip(f"no checkpoint {path}")
        model = load_model(spec, str(path))
    else:
        torch.manual_seed(20261014)
        mod, fn = spec.split(":")
        model = getattr(importlib.import_module(mod), fn)()
    return model.eval(), shape


def _close(got, want, what):
    diff = (got - want).abs()
    tol = 1e-10 * (1.0 + float(want.abs().max()))
    if float(diff.max()) > tol:
        i = int(diff.flatten().argmax())
        pytest.fail(f"{what}: max |diff| {float(diff.max()):.3e} > {tol:.1e} at flat index {i}: "
                    f"got {float(got.flatten()[i])!r}, want {float(want.flatten()[i])!r}")


def _check_model(name: str, ckpt: bool):
    model, shape = _build(name, ckpt)
    ref = copy.deepcopy(model).double().eval()
    n_gemm = len(gemm_names(model))
    gen = torch.Generator().manual_seed(7)
    x = torch.randn((3,) + shape, generator=gen, dtype=torch.float64)
    inventory = set()
    for l in range(n_gemm):
        P = build_program(model, l)
        inventory |= set(P.kinds())
        F1, f2, _t, _n, _nx = split_layer(ref, l)
        with torch.no_grad():
            z_ref = F1(x)
        z, consts = P.capture(x)
        _close(z, z_ref, f"{name} L{l:02d} F1")
        if isinstance(model, nn.Sequential):
            assert not P.needs_x, f"{name} L{l:02d}: a Sequential F2 cannot read the image"
        if l == n_gemm - 1:
            assert P.ops == [] and P.out_slot == 0, f"{name}: the final layer's F2 is the identity"
            continue
        D = z[0].numel()
        scale = 3.0 * float(z.abs().max()) + 1.0
        cases = [("clean", z)]
        for k in sorted({1, 7, min(64, D), D}):
            zz = z.clone().reshape(3, -1)
            for b in range(3):
                cells = torch.randperm(D, generator=gen)[:k]
                zz[b, cells] += scale * (2 * torch.rand(k, generator=gen, dtype=torch.float64) - 1)
            cases.append((f"{k} cells", zz.reshape(z.shape)))
        for what, zc in cases:
            with torch.no_grad():
                want = f2(zc, x)
            _close(P.run(zc, consts), want, f"{name} L{l:02d} F2 {what}")
    assert inventory <= set(AFFINE) | set(PIECEWISE)
    return inventory


@pytest.mark.parametrize("name", sorted(MODELS))
def test_program_equals_judge_split_random_weights(name):
    # Wrong: a cut one node early or late, a dropped skip constant, a pool or
    # flatten with the wrong parameters, a residual branch read from z.
    _check_model(name, ckpt=False)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_program_equals_judge_split_trained_weights(name):
    # Wrong: anything that only shows with real magnitudes (bias folding, scales).
    _check_model(name, ckpt=True)


@pytest.mark.parametrize("ckpt", [False, True], ids=["random", "trained"])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_input_cut_is_the_whole_network(name, ckpt):
    # Wrong: an input cut that drops the first GEMM, keeps a stale constant, or
    # reads the image through a side path instead of slot 0.
    model, shape = _build(name, ckpt)
    ref = copy.deepcopy(model).double().eval()
    P = build_program(model, INPUT)
    assert P.target == "input" and not P.needs_x, (name, P.consts)
    gen = torch.Generator().manual_seed(11)
    x = torch.randn((3,) + shape, generator=gen, dtype=torch.float64)
    z, consts = P.capture(x)
    _close(z, x, f"{name} input capture")
    with torch.no_grad():
        want = ref(x)
    _close(P.run(x, consts), want, f"{name} input program")


def test_inventory_of_the_eight_models():
    # Wrong: an operation silently mapped to the wrong kind.
    seen = set()
    for name in MODELS:
        seen |= _check_model(name, ckpt=False)
    assert seen == {"conv2d", "linear", "relu", "maxpool", "avgpool", "flatten", "add"}, seen


# L00 stem, L01 b1.conv1, L02 b1.conv2, L03 b2.conv1, L04 b2.conv2, L05 b2.shortcut,
# L06 b3.conv1, L07 b3.conv2, L08 b3.shortcut, L09 fc. A conv2 or shortcut feeds the
# skip-add, so its requantizer writes at the scale of the GEMMs that read the sum.
RESIDUAL_CONSUMERS = {0: (1,), 1: (2,), 2: (3, 5), 3: (4,), 4: (6, 8), 5: (6, 8), 6: (7,),
                      7: (9,), 8: (9,), 9: ()}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_consumers_of_each_requantizer(name):
    # Wrong: rail (a) read from a GEMM that does not read the requantizer's tensor,
    # e.g. the next layer index across a skip-add.
    model, _shape = _build(name, ckpt=False)
    n = len(gemm_names(model))
    for l in range(n):
        got = build_program(model, l).consumers
        if isinstance(model, nn.Sequential):
            assert got == ((l + 1,) if l < n - 1 else ()), (name, l, got)
        else:
            assert got == RESIDUAL_CONSUMERS[l], (name, l, got)


# ResNet-8's block-3 conv2 and shortcut reach the FC through the skip-add, ReLU and
# the 8x8 average pooling; no other requantizer of the eight models crosses a pooling.
POOLED = {("resnet8", 7): "pool", ("resnet8", 8): "pool"}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_average_pooling_on_the_way_to_the_consumers(name):
    # Wrong: rail (a) of block-3 taken from the FC's range, measured after the pooling,
    # or a pooling reported for a requantizer whose consumer reads it directly.
    model, _shape = _build(name, ckpt=False)
    for l in range(len(gemm_names(model))):
        got = build_program(model, l).pool_on_path
        assert got == POOLED.get((name, l)), (name, l, got)


def test_rail_a_through_a_pooling():
    # Wrong: the consumer's A used behind a pooling, or a silent fallback to it when the
    # pooling's range is missing.
    from phase2.seuline.fault_line import INT8_MAX, rails
    calib = {"layers": {"0": {"A": 1.0, "has_downstream_requant": True},
                        "1": {"A": 4.0, "has_downstream_requant": False}}}
    assert rails(calib, 0, "a", (1,)) == (-4.0 * 128 / INT8_MAX, 4.0)
    with pytest.raises(ValueError, match="pool"):
        rails(calib, 0, "a", (1,), "pool")
    with pytest.raises(ValueError, match="pool"):
        rails(calib, 0, "a", (1,), "pool", {"other": 30.0})
    assert rails(calib, 0, "a", (1,), "pool", {"pool": 30.0}) == (-30.0 * 128 / INT8_MAX, 30.0)
    assert rails(calib, 1, "a", (), "pool", {"pool": 30.0}) is None


class _Sigmoid(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 2, 3), nn.Sigmoid(), nn.Flatten(), nn.Linear(2 * 4 * 4, 3))

    def forward(self, x):
        return self.net(x)


class _Twice(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(2, 2, 3, padding=1)
        self.fc = nn.Linear(2 * 6 * 6, 3)

    def forward(self, x):
        return self.fc(torch.flatten(self.c(torch.relu(self.c(x))), 1))


class _Scaled(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(1, 2, 3)
        self.fc = nn.Linear(2 * 4 * 4, 3)

    def forward(self, x):
        return self.fc(torch.flatten(torch.relu(self.c(x)) * 2.0, 1))


@pytest.mark.parametrize("model", [_Sigmoid(), _Twice(), _Scaled()], ids=["sigmoid", "twice", "scaled"])
def test_unsupported_fails_loud(model):
    # Wrong: an unknown operation (nonlinear, or a target called twice) accepted
    # and treated as affine, which would make the line restriction inexact.
    with pytest.raises(NotImplementedError):
        build_program(model, 0)


def test_dropout_is_identity_in_eval():
    # Wrong: Dropout kept as an operation that changes values in the program.
    m = nn.Sequential(nn.Conv2d(1, 2, 3), nn.ReLU(), nn.Dropout(0.5), nn.Flatten(), nn.Linear(32, 3)).train()
    P = build_program(m, 0)
    assert P.kinds() == ["relu", "identity", "flatten", "linear"]
