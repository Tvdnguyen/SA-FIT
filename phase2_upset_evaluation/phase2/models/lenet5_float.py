"""Float-twin of LeNet-5 (no Requantize) — the SECOND architecture proving the
Phase-2 pipeline is model-agnostic (constraint #1: tested on >=2 architectures).

Same Conv/FC topology as the Phase-1 INT model
(``phase1_fault_library/phase1/models/lenet5.py``) but Requantize stripped and
float32 params. MNIST input (1, 28, 28) — a different channel count AND spatial
size from TrafficSignNet (3, 32, 32), so a clean run here exercises the driver's
``--input-shape`` and shape-derivation paths, not just a re-skin.

Conv/Linear ordinals (``layer_idx``) and their pre-activation shapes:

    [00] Conv2d(1, 6, 5, pad=0)    28x28 -> pre-act (6, 24, 24)   layer_idx 0
    [03] Conv2d(6, 16, 5, pad=0)   12x12 -> pre-act (16, 8, 8)    layer_idx 1
    [08] Linear(256, 120)          -> pre-act (120,)              layer_idx 2
    [10] Linear(120, 84)           -> pre-act (84,)               layer_idx 3
    [12] Linear(84, 10)            -> pre-act (10,)               layer_idx 4 (final)
"""

from __future__ import annotations

import torch.nn as nn

# Optional cross-check consumed by the model-agnostic driver (same contract as
# TrafficSignNetFloat). The driver trusts the library-derived shape; this only
# catches a wrong --model / --target-layer pairing early.
EXPECTED_SHAPES = {
    0: (6, 24, 24),
    1: (16, 8, 8),
    2: (120,),
    3: (84,),
    4: (10,),
}


def LeNet5Float() -> nn.Sequential:
    """Build the float LeNet-5 twin (standard init, float32) for MNIST."""
    model = nn.Sequential(
        nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0, bias=True),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        nn.Flatten(),
        nn.Linear(16 * 4 * 4, 120, bias=True),
        nn.ReLU(),
        nn.Linear(120, 84, bias=True),
        nn.ReLU(),
        nn.Linear(84, 10, bias=True),
    )
    return model.float()
