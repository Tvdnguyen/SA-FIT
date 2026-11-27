"""F2 of a float twin as an explicit program of piecewise-linear operations.

Restricting F2 to a line needs every operation of F2 by name: an affine map is
applied to all points of a segment at once, while a ReLU or a max pool may add
breakpoints. ``build_program`` traces the twin with torch.fx, cuts the graph at
the target layer and keeps the nodes its output reaches. A node outside that set
which F2 still reads (the skip branch of a residual block) does not depend on
``z``; it is a constant of the image, recomputed from ``x`` by ``capture``.

Supported: Conv2d, Linear, ReLU, MaxPool2d, AvgPool2d, Flatten, Identity, Dropout
in eval mode, and the sum of two tensors. Anything else fails loud, because an
unknown operation may be nonlinear between breakpoints and break exactness.
"""

from __future__ import annotations

import copy
import operator
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import fx, nn

AFFINE = ("conv2d", "linear", "avgpool", "flatten", "add", "identity")
PIECEWISE = ("relu", "maxpool")


@dataclass(frozen=True)
class Op:
    kind: str
    ins: tuple
    out: int
    p: dict = field(default_factory=dict)


def _pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


def apply(op: Op, *xs: torch.Tensor) -> torch.Tensor:
    """Evaluate one operation on a batch; the leading dimension is the batch."""
    p = op.p
    if op.kind == "conv2d":
        return F.conv2d(xs[0], p["weight"], p["bias"], p["stride"], p["padding"], p["dilation"])
    if op.kind == "linear":
        return F.linear(xs[0], p["weight"], p["bias"])
    if op.kind == "relu":
        return torch.relu(xs[0])
    if op.kind == "maxpool":
        return F.max_pool2d(xs[0], p["kernel"], p["stride"], p["padding"], p["dilation"],
                            ceil_mode=p["ceil_mode"])
    if op.kind == "avgpool":
        return F.avg_pool2d(xs[0], p["kernel"], p["stride"], p["padding"], ceil_mode=p["ceil_mode"],
                            count_include_pad=p["count_include_pad"],
                            divisor_override=p["divisor_override"])
    if op.kind == "flatten":
        return torch.flatten(xs[0], p["start_dim"], p["end_dim"])
    if op.kind == "add":
        return xs[0] + xs[1]
    if op.kind == "identity":
        return xs[0]
    raise ValueError(f"unknown operation {op.kind!r}")


def _module_op(m: nn.Module, dtype) -> tuple[str, dict]:
    t = lambda v: None if v is None else v.detach().to(dtype).clone()
    if type(m) is nn.Conv2d:
        if m.groups != 1 or isinstance(m.padding, str) or m.padding_mode != "zeros":
            raise NotImplementedError(f"Conv2d groups={m.groups} padding={m.padding!r} "
                                      f"mode={m.padding_mode!r}")
        return "conv2d", {"weight": t(m.weight), "bias": t(m.bias), "stride": _pair(m.stride),
                          "padding": _pair(m.padding), "dilation": _pair(m.dilation)}
    if type(m) is nn.Linear:
        return "linear", {"weight": t(m.weight), "bias": t(m.bias)}
    if type(m) is nn.ReLU:
        return "relu", {}
    if type(m) is nn.MaxPool2d:
        if m.return_indices:
            raise NotImplementedError("MaxPool2d with return_indices")
        return "maxpool", {"kernel": _pair(m.kernel_size), "stride": _pair(m.stride or m.kernel_size),
                           "padding": _pair(m.padding), "dilation": _pair(m.dilation),
                           "ceil_mode": bool(m.ceil_mode)}
    if type(m) is nn.AvgPool2d:
        return "avgpool", {"kernel": _pair(m.kernel_size), "stride": _pair(m.stride or m.kernel_size),
                           "padding": _pair(m.padding), "ceil_mode": bool(m.ceil_mode),
                           "count_include_pad": bool(m.count_include_pad),
                           "divisor_override": m.divisor_override}
    if type(m) is nn.Flatten:
        return "flatten", {"start_dim": m.start_dim, "end_dim": m.end_dim}
    if type(m) is nn.Identity:
        return "identity", {}
    if type(m) is nn.Dropout:
        if m.training:
            raise NotImplementedError("Dropout in training mode")
        return "identity", {}
    raise NotImplementedError(f"module {type(m).__name__} is not a supported F2 operation")


def _function_op(node: fx.Node) -> tuple[str, dict, list]:
    """Kind, parameters and tensor arguments of a call_function / call_method node."""
    tgt, args, kw = node.target, list(node.args), dict(node.kwargs)
    kw.pop("inplace", None)
    if node.op == "call_function" and tgt in (F.relu, torch.relu) and not kw and len(args) == 1:
        return "relu", {}, args
    if node.op == "call_method" and tgt == "relu" and not kw and len(args) == 1:
        return "relu", {}, args
    if node.op == "call_function" and tgt in (operator.add, torch.add) and not kw:
        if len(args) == 2 and all(isinstance(a, fx.Node) for a in args):
            return "add", {}, args
    if (node.op == "call_function" and tgt is torch.flatten) or (node.op == "call_method"
                                                                  and tgt == "flatten"):
        start = kw.pop("start_dim", args[1] if len(args) > 1 else 0)
        end = kw.pop("end_dim", args[2] if len(args) > 2 else -1)
        if not kw:
            return "flatten", {"start_dim": int(start), "end_dim": int(end)}, args[:1]
    raise NotImplementedError(f"{node.op} {tgt!r} with args {node.args} kwargs {node.kwargs} "
                              "is not a supported F2 operation")


def gemm_names(model: nn.Module) -> list[str]:
    """Qualified names of every Conv2d/Linear in registration order (the library's layer_idx)."""
    return [n for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


class _Recorder(fx.Interpreter):
    def __init__(self, gm, keep):
        super().__init__(gm)
        self.keep = keep
        self.seen = {}

    def run_node(self, n):
        v = super().run_node(n)
        if n.name in self.keep:
            self.seen[n.name] = v
        return v


@dataclass
class Program:
    """F2 as ``ops`` over numbered slots; slot 0 holds ``z``, ``consts`` the image constants."""

    ops: list
    n_slots: int
    out_slot: int
    consts: dict            # slot -> fx node name
    target: str
    target_node: str
    relu_after_target: bool
    gm: fx.GraphModule
    dtype: torch.dtype
    consumers: tuple = ()   # GEMM indices whose operand the target's requantizer writes
    pool_on_path: str | None = None   # average pooling between the target and its consumers

    @property
    def needs_x(self) -> bool:
        return bool(self.consts)

    def kinds(self) -> list[str]:
        return [o.kind for o in self.ops]

    def capture(self, x: torch.Tensor):
        """``z = F1(x)`` and the constants F2 reads, from one pass of the twin on ``x``."""
        keep = {self.target_node, *self.consts.values()}
        rec = _Recorder(self.gm, keep)
        with torch.no_grad():
            rec.run(x.to(self.dtype))
        return rec.seen[self.target_node], {s: rec.seen[n] for s, n in self.consts.items()}

    def run(self, z: torch.Tensor, consts: dict) -> torch.Tensor:
        """F2 on a batch of ``z``; every constant carries the same leading dimension."""
        v = [None] * self.n_slots
        v[0] = z.to(self.dtype)
        for s, c in consts.items():
            v[s] = c
        with torch.no_grad():
            for op in self.ops:
                v[op.out] = apply(op, *(v[i] for i in op.ins))
        return v[self.out_slot]


INPUT = -1


def build_program(twin: nn.Module, layer_idx: int, dtype=torch.float64) -> Program:
    """Trace a copy of ``twin`` in ``dtype`` and cut it after its ``layer_idx``-th GEMM.

    ``layer_idx = INPUT`` cuts at the model input: F2 is then the whole network,
    the case of input-space segments (VNN-COMP gate).
    """
    model = copy.deepcopy(twin).to(dtype).eval()
    names = gemm_names(model)
    if not INPUT <= layer_idx < len(names):
        raise IndexError(f"layer {layer_idx} outside [{INPUT}, {len(names)})")
    gm = fx.symbolic_trace(model)
    if layer_idx == INPUT:
        target = "input"
        hits = [n for n in gm.graph.nodes if n.op == "placeholder"]
    else:
        target = names[layer_idx]
        hits = [n for n in gm.graph.nodes if n.op == "call_module" and n.target == target]
    if len(hits) != 1:
        raise NotImplementedError(f"target {target!r} is called {len(hits)} times in forward")
    tnode = hits[0]

    down = set()
    for n in gm.graph.nodes:
        if any(a is tnode or a in down for a in n.all_input_nodes):
            down.add(n)
    modules = dict(gm.named_modules())
    slot = {tnode: 0}
    consts = {}
    ops = []
    out_slot = None
    nxt = 1
    for n in gm.graph.nodes:
        if n.op == "output":
            res = n.args[0]
            if not isinstance(res, fx.Node):
                raise NotImplementedError("the model must return one tensor")
            if res is not tnode and res not in down:
                raise NotImplementedError("the output does not depend on the target layer")
            out_slot = slot[res]
            continue
        if n not in down:
            continue
        if n.op == "call_module":
            kind, p = _module_op(modules[n.target], dtype)
            if kind in ("conv2d", "linear"):
                p = {**p, "gemm": names.index(n.target)}
            args = list(n.args)
            if len(args) != 1 or n.kwargs:
                raise NotImplementedError(f"module {n.target} called with {n.args} {n.kwargs}")
        elif n.op in ("call_function", "call_method"):
            kind, p, args = _function_op(n)
        else:
            raise NotImplementedError(f"node {n.op} {n.target} inside F2")
        ins = []
        for a in args:
            if not isinstance(a, fx.Node):
                raise NotImplementedError(f"non-tensor argument {a!r} of {n.name}")
            if a not in slot:
                slot[a] = nxt
                consts[nxt] = a.name
                nxt += 1
            ins.append(slot[a])
        slot[n] = nxt
        ops.append(Op(kind, tuple(ins), nxt, p))
        nxt += 1
    users = list(tnode.users)
    relu_after = bool(users) and all(
        (u.op == "call_module" and type(modules[u.target]) is nn.ReLU)
        or (u.op != "call_module" and _is_relu_node(u)) for u in users)
    cons, pool = _consumers(tnode, names, modules)
    return Program(ops=ops, n_slots=nxt, out_slot=out_slot, consts=consts, target=target,
                   target_node=tnode.name, relu_after_target=relu_after, gm=gm, dtype=dtype,
                   consumers=cons, pool_on_path=pool)


def _is_add(n: fx.Node) -> bool:
    return n.op == "call_function" and n.target in (operator.add, torch.add)


def _consumers(tnode: fx.Node, names: list, modules: dict) -> tuple[tuple, str | None]:
    """The GEMMs that read the tensor the target's requantizer writes, and the
    average pooling on the way to them, if any.

    Followed through elementwise ops and pooling, a path either meets a GEMM
    directly or first meets a skip-add. A requantizer feeding a GEMM writes at
    that GEMM's operand scale; one feeding a skip-add writes at the scale of the
    sum, which is the operand scale of the GEMM that reads the sum (the rule
    the author fixed for rails (a) on 2026-10-14). Direct GEMMs therefore take
    precedence over those reached after an add. The consumer's range is measured
    after an average pooling, which shrinks it, so a requantizer whose path
    crosses one writes at the pooling's input range instead (author, 2026-10-17).
    """
    index = {name: i for i, name in enumerate(names)}
    direct, after_add = {}, {}
    stack = [(u, False, None) for u in tnode.users]
    seen = set()
    while stack:
        n, crossed, pool = stack.pop()
        if (n, crossed, pool) in seen:
            continue
        seen.add((n, crossed, pool))
        if n.op == "call_module" and n.target in index:
            (after_add if crossed else direct).setdefault(index[n.target], set()).add(pool)
            continue
        crossed = crossed or _is_add(n)
        if n.op == "call_module" and type(modules[n.target]) is nn.AvgPool2d:
            if pool is not None:
                raise NotImplementedError(f"{tnode.name}: two average poolings on one path")
            pool = n.target
        stack.extend((u, crossed, pool) for u in n.users)
    chosen = direct or after_add
    pools = set().union(*chosen.values()) if chosen else set()
    if len(pools) > 1:
        raise NotImplementedError(f"{tnode.name}: the paths to the consumers differ in pooling")
    return tuple(sorted(chosen)), (pools.pop() if pools else None)


def _is_relu_node(n: fx.Node) -> bool:
    try:
        return _function_op(n)[0] == "relu"
    except NotImplementedError:
        return False
