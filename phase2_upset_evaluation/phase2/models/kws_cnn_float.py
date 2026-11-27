"""Float twin of the Hello Edge keyword-spotting CNN-S (``phase1_fault_library/phase1/models/kws_cnn.py``).

Input: the (1, 49, 10) MFCC of ``phase2.kws_features``. Same Conv/FC topology as
the Phase-1 INT model, Requantize stripped, float32 parameters; the training
network adds dropout, which the twin leaves out (identity at inference).

Conv/Linear ordinals (``layer_idx``) and their pre-activation shapes:
    [00] Conv2d(1, 28, (10, 4))               -> pre-act (28, 40, 7)   layer_idx 0
    [02] Conv2d(28, 30, (10, 4), stride (2,1)) -> pre-act (30, 16, 4)   layer_idx 1
    [05] Linear(1920, 16)                     -> pre-act (16,)         layer_idx 2 (no activation)
    [06] Linear(16, 128)                      -> pre-act (128,)        layer_idx 3
    [08] Linear(128, 12)                      -> pre-act (12,)         layer_idx 4 (final)
"""
from __future__ import annotations

import torch.nn as nn

EXPECTED_SHAPES = {
    0: (28, 40, 7),
    1: (30, 16, 4),
    2: (16,),
    3: (128,),
    4: (12,),
}


def KWSCNNFloat(num_classes: int = 12) -> nn.Sequential:
    """Build the flat float KWS CNN-S twin (standard init, float32)."""
    model = nn.Sequential(
        nn.Conv2d(1, 28, kernel_size=(10, 4), stride=1, padding=0, bias=True),
        nn.ReLU(),
        nn.Conv2d(28, 30, kernel_size=(10, 4), stride=(2, 1), padding=0, bias=True),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(30 * 16 * 4, 16, bias=True),
        nn.Linear(16, 128, bias=True),
        nn.ReLU(),
        nn.Linear(128, num_classes, bias=True),
    )
    return model.float()
