"""Loading a network from its module path and its checkpoint."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


def load_model(model_module: str, checkpoint: Optional[str]) -> nn.Module:
    """Import ``"<dotted.module>:<callable>"``, build the network and load ``checkpoint``.

    The callable takes no arguments and returns an ``nn.Module``. Without a
    checkpoint the network keeps its initialization.
    """
    import importlib

    if ":" not in model_module:
        raise ValueError(
            f"--model-module must be 'mod:Callable', got {model_module!r}"
        )
    mod_path, fn_name = model_module.split(":", 1)
    mod = importlib.import_module(mod_path)
    ctor = getattr(mod, fn_name)
    model = ctor()
    if not isinstance(model, nn.Module):
        raise TypeError(
            f"{model_module}: expected nn.Module, got {type(model).__name__}"
        )
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
    return model
