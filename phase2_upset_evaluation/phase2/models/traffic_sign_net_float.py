"""Float-twin of TrafficSignNet (no Requantize).

Same Conv/FC topology as the Phase-1 INT model
(``phase1_fault_library/phase1/models/traffic_sign_net.py``) but:

  * Requantize stripped.
  * float32 parameters, standard PyTorch init.

Conv/Linear ordinals (``layer_idx``) and their pre-activation shapes:

    [00] Conv2d(3, 16, 3, pad=1)   -> pre-act (16, 32, 32)   layer_idx 0
    [03] Conv2d(16, 32, 3, pad=1)  -> pre-act (32, 16, 16)   layer_idx 1
    [06] Conv2d(32, 64, 3, pad=1)  -> pre-act (64, 8, 8)     layer_idx 2
    [10] Linear(1024, 128)         -> pre-act (128,)         layer_idx 3
    [12] Linear(128, 43)           -> pre-act (43,)          layer_idx 4 (final)

Note the full-Sequential positions differ from the INT model (no Requantize),
but the Conv/Linear ORDINAL (layer_idx) is identical — that ordinal is what the
library and the model split key on. Splitting must use the *twin* (or the INT
model passed through ``to_float_twin``), whose positions are stable.
"""

from __future__ import annotations

import torch.nn as nn

# Optional belt-and-suspenders cross-check consumed by the (model-agnostic)
# driver: maps layer_idx (Conv/Linear ordinal) -> pre-activation shape. The
# driver trusts the library-derived shape; this only catches a wrong --model /
# --target-layer / library pairing early. A plugin without it works fine.
EXPECTED_SHAPES = {
    0: (16, 32, 32),
    1: (32, 16, 16),
    2: (64, 8, 8),
    3: (128,),
    4: (43,),
}


def TrafficSignNetFloat() -> nn.Sequential:
    """Build the float TrafficSignNet twin (standard init, float32)."""
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        nn.Flatten(),
        nn.Linear(64 * 4 * 4, 128, bias=True),
        nn.ReLU(),
        nn.Linear(128, 43, bias=True),
    )
    return model.float()
