"""The float twin of an INT8 network: every Requantize removed, float32.

``to_float_twin`` replaces every ``Requantize`` with ``nn.Identity`` (keeping the
Sequential positions stable so ``layer_idx -> position`` lookups are unaffected)
and casts the whole module to float32. The calibration and the INT8 chain of
Stage 2 start from this network.

Requantize is detected *structurally*, by class name and the canonical ``shift``
attribute, so this module does not import the Stage-1 model definitions.
"""

from __future__ import annotations

import torch.nn as nn


def _is_requantize(m: nn.Module) -> bool:
    """Structural Requantize detection (no Phase-1 import, constraint #4)."""
    if type(m).__name__ != "Requantize" or not hasattr(m, "shift"):
        return False
    # Paranoia: Phase-1 forbids shift<0; re-assert here.
    if int(m.shift) < 0:
        raise ValueError(
            f"to_float_twin: Requantize has shift={m.shift} < 0 — "
            "corrupt model definition."
        )
    return True


def to_float_twin(model: nn.Module) -> tuple[nn.Module, int]:
    """Replace every Requantize with nn.Identity, cast to float32.

    Detection is structural (no Phase-1 import, constraint #4):
    ``type(m).__name__ == "Requantize"`` AND ``hasattr(m, "shift")``. The
    ``shift`` attribute is the canonical marker set by Phase-1's op_helpers.

    Two paths, same contract:

      * ``nn.Sequential`` — rebuilt positionally (the original path, kept
        byte-identical so ``layer_idx -> position`` lookups and every existing
        TrafficSignNet/LeNet-5 run are unaffected).
      * any other ``nn.Module`` — recursive ``named_modules()`` walk that
        ``setattr``s an ``nn.Identity`` over each Requantize **in place**, which
        is the only option for a graph model (SmallResNet) where there is no
        positional list to rebuild. The returned twin IS the input object.

    Module instances are **shared** with the input ``model`` (no deepcopy).
    ``.float()`` mutates the shared Conv2d/Linear parameters in place — this is
    intentional (the plan mandates sharing instances); callers that need
    isolation must wrap the model load.

    Returns
    -------
    (twin, n_requantize_replaced)
        ``n_requantize_replaced`` lets the caller's test fail loud if the count
        is unexpected (4 for TrafficSignNet; 0 for a hand-written float twin).
    """
    if not isinstance(model, nn.Module):
        raise TypeError(
            f"to_float_twin: expected nn.Module, got {type(model).__name__}"
        )

    if not isinstance(model, nn.Sequential):
        # Graph model: replace in place via the parent module's attribute.
        # named_modules() is materialised first — the walk mutates the tree.
        n_requant = 0
        for name, m in list(model.named_modules()):
            if not name or not _is_requantize(m):
                continue
            if "." in name:
                parent_name, attr = name.rsplit(".", 1)
                parent = model.get_submodule(parent_name)
            else:
                parent, attr = model, name
            setattr(parent, attr, nn.Identity())
            n_requant += 1
        return model.float(), n_requant

    children = list(model.children())
    replaced: list[nn.Module] = []
    n_requant = 0
    for m in children:
        if _is_requantize(m):
            replaced.append(nn.Identity())
            n_requant += 1
        else:
            replaced.append(m)

    twin = nn.Sequential(*replaced)
    twin = twin.float()

    if len(twin) != len(children):
        raise AssertionError(
            f"to_float_twin: length changed ({len(children)} -> {len(twin)}); "
            "Requantize must be replaced, not removed."
        )
    return twin, n_requant
