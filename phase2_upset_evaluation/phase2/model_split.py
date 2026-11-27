"""Split of a network at a target layer.

A target layer is named by ``layer_idx``, its 0-based ordinal among the Conv2d
and Linear modules, the index of the Stage-1 library files. The network splits
into

    F1 = the layers up to and including the target layer,
    F2 = the layers after it,

by a slice of an ``nn.Sequential`` or, for any topology, by the substitution
split below. Module instances are shared with the input network, so no
parameter is copied.

The Requantize -> Identity replacement in ``float_twin`` keeps Sequential
positions stable, so the same ``layer_idx -> position`` map holds for both the
INT8 network and the float twin.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def enumerate_sa_layers(
    model: nn.Sequential,
) -> list[tuple[int, nn.Module]]:
    """List the (full_position, module) of every Conv2d/Linear in order.

    ``full_position`` is the index inside the FULL Sequential (so it is the
    position used to slice F1/F2), and the list order is the ``layer_idx``
    ordinal used by the Phase-1 library. For TrafficSignNet this returns
    positions [(0,Conv2d),(4,Conv2d),(8,Conv2d),(13,Linear),(16,Linear)].

    Conv/Linear detection is exact-class (no quantized subclasses, no
    Conv1d/Conv3d) — the framework is 2-D CNN only.
    """
    if not isinstance(model, nn.Sequential):
        raise TypeError(
            f"enumerate_sa_layers: expected nn.Sequential, got "
            f"{type(model).__name__}"
        )
    return [
        (i, m)
        for i, m in enumerate(model.children())
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]


# --------------------------------------------------------------------------- #
# General (topology-agnostic) split — "substitution split"                     #
# --------------------------------------------------------------------------- #
#
# An ``nn.Sequential`` slice cannot express a cut inside a residual block: the
# skip branch is computed from the block's *input*, so it crosses the cut. The
# substitution split sidesteps graph surgery entirely:
#
#   F1(x)     = the full model run until the target layer produces its output,
#               which is returned (the rest of the forward is skipped).
#   F2(z, x)  = the full model run on x, with the target layer's output
#               REPLACED by z. Every skip path is therefore recomputed inside
#               F2 from x — no branch is lost, no module is duplicated.
#
# x enters F2 as a fixed input, so only the cells of z differ from the clean
# forward.
#
# Cost: F2 recomputes the layers between the model input and the target layer
# (their results are discarded because the target's output is substituted).
# That overhead is on the forward only, and it buys full topology independence.


class _StopForward(Exception):
    """Carries the captured target-layer output out of an aborted forward."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__("target layer reached")
        self.value = value


class _ZInjector(nn.Module):
    """Stands in for the target layer inside F2: ignores its input, returns z.

    ``z`` is set on the instance immediately before the wrapped model runs. The
    real target module is never executed inside F2.
    """

    def __init__(self) -> None:
        super().__init__()
        self._z: torch.Tensor | None = None

    def forward(self, *_args, **_kwargs) -> torch.Tensor:
        if self._z is None:
            raise RuntimeError(
                "_ZInjector: forward called with no z set — the injector must "
                "only run inside SubstitutionF2.forward."
            )
        return self._z


class CaptureF1(nn.Module):
    """``F1`` for a general topology: run ``model`` until the target layer.

    Returns that layer's pre-activation output and aborts the rest of the
    forward via a sentinel exception, so nothing downstream of the cut is paid
    for. Module instances are shared with ``model`` (no deepcopy).
    """

    def __init__(self, model: nn.Module, target: nn.Module) -> None:
        super().__init__()
        self.model = model
        # Held in a plain list so nn.Module.__setattr__ does not register the
        # target a second time (it already lives inside ``model``).
        self._target_ref = [target]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def _hook(_m, _inp, out):
            raise _StopForward(out)

        handle = self._target_ref[0].register_forward_hook(_hook)
        try:
            self.model(x)
        except _StopForward as stop:
            return stop.value
        finally:
            handle.remove()
        raise RuntimeError(
            "CaptureF1: the target layer never executed — it is not reachable "
            "from this model's forward for the given input."
        )


class SubstitutionF2(nn.Module):
    """``F2`` for a general topology: ``forward(z, x)`` == model(x) with the
    target layer's output replaced by ``z``.

    The swap is done by ``setattr`` on the target's parent for the duration of
    the forward and restored in a ``finally`` — so the module tree is unchanged
    outside this call, and ``CaptureF1`` (which shares the same ``model``) is
    never affected.
    """

    def __init__(
        self, model: nn.Module, parent: nn.Module, attr: str,
        target: nn.Module,
    ) -> None:
        super().__init__()
        self.model = model
        self.injector = _ZInjector()
        # Plain tuple -> not re-registered as submodules.
        self._loc = (parent, attr, target)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        parent, attr, target = self._loc
        self.injector._z = z
        setattr(parent, attr, self.injector)
        try:
            return self.model(x)
        finally:
            setattr(parent, attr, target)
            self.injector._z = None


def enumerate_sa_layers_general(
    model: nn.Module,
) -> list[tuple[str, nn.Module]]:
    """List ``(qualified_name, module)`` of every Conv2d/Linear, in order.

    ``named_modules()`` yields registration order, which is the order Phase-1's
    Algorithm-1 profiler used to assign ``layer_idx`` ordinals — so element
    ``k`` is library ``layer_idx == k``. Cross-check the names against
    ``runs/tmaps/<model>_<DF>_PE<r>x<c>/_layers.log`` when wiring a new model.
    """
    return [
        (name, m)
        for name, m in model.named_modules()
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]


def locate_sa_layer(
    model: nn.Module, layer_idx: int,
) -> tuple[nn.Module, str, nn.Module, str, int]:
    """Resolve ``layer_idx`` -> ``(parent, attr, target, qualified_name, n_gemm)``."""
    gemm = enumerate_sa_layers_general(model)
    n_gemm = len(gemm)
    if not (0 <= layer_idx < n_gemm):
        raise IndexError(
            f"locate_sa_layer: layer_idx={layer_idx} out of range [0,{n_gemm}); "
            f"model has {n_gemm} Conv2d/Linear layers."
        )
    name, target = gemm[layer_idx]
    if "." in name:
        parent_name, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
    else:
        parent, attr = model, name
    return parent, attr, target, name, n_gemm
