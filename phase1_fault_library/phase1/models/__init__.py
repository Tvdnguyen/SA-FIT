"""Production CNN classifiers used to generate the Phase 1 fault library.

Locked architectures + their PE-array size assumptions:

  - LeNet-5         (MNIST, 28x28x1, 10 classes)      → PE = 8x8
  - TrafficSignNet  (GTSRB, 32x32x3, 43 classes)      → PE = 8x8
  - SmallResNet     (CIFAR-10, 32x32x3, 10 classes)   → PE = 16x16
  - cifar_wide_kw   (CIFAR-10, 32x32x3, 10 classes)   → PE = 8x8  (OVAL21 benchmark)
  - cifar_base_kw   (CIFAR-10, 32x32x3, 10 classes)   → PE = 8x8  (OVAL21 benchmark)
  - cifar_deep_kw   (CIFAR-10, 32x32x3, 10 classes)   → PE = 8x8  (OVAL21 benchmark)
  - cifar_colt      (CIFAR-10, 32x32x3, 10 classes)   → PE = 8x8  (VNN-COMP cifar2020, COLT 2/255)
  - resnet8         (CIFAR-10, 32x32x3, 10 classes)   → PE = 8x8  (MLPerf Tiny image classification)
  - alexnet         (CIFAR-10, 32x32x3, 10 classes)   → PE = 8x8  (CIFAR AlexNet of the SFI literature)
  - kws_cnn         (Speech Commands, 1x49x10 MFCC, 12 classes) → PE = 8x8  (Hello Edge CNN-S)
  - vgg16           (CIFAR-10, 32x32x3, 10 classes)   → PE = 8x8  (VGG-16-BN, BN folded)

For Phase 1 we only care about per-layer location mapping on the output
feature map of Conv2d / Linear layers (proposal §3.1). Therefore:

  - Weights are filled with random non-zero INT-valued floats (see
    `_set_int_params`). Stimulus generation uses INT8 non-zero values too.
  - Other layer types (ReLU, MaxPool2d, AvgPool2d, Flatten, Requantize, Add
    in residual blocks) are pass-through; they are NOT injected and NOT
    profiled. Algorithm 1 / Algorithm 2 target Conv2d and Linear exclusively.
"""

from .lenet5 import lenet5
from .traffic_sign_net import traffic_sign_net
from .small_resnet import small_resnet, SmallResNet
from .cifar_wide_kw import cifar_wide_kw
from .cifar_base_kw import cifar_base_kw
from .cifar_deep_kw import cifar_deep_kw
from .cifar_colt import cifar_colt
from .resnet8 import resnet8
from .alexnet import alexnet
from .kws_cnn import kws_cnn
from .vgg16 import vgg16

# Per-model PE-array lock — change here, not in callers.
PE_LOCK: dict[str, tuple[int, int]] = {
    "lenet5":          (8, 8),
    "traffic_sign_net": (8, 8),
    "small_resnet":    (16, 16),
    "cifar_wide_kw":   (8, 8),
    "cifar_base_kw":   (8, 8),
    "cifar_deep_kw":   (8, 8),
    "cifar_colt":      (8, 8),
    "resnet8":         (8, 8),
    "alexnet":         (8, 8),
    "kws_cnn":         (8, 8),
    "vgg16":           (8, 8),
}

# Per-model dummy input shape for Phase 1 profiling.
INPUT_SHAPE: dict[str, tuple[int, int, int, int]] = {
    "lenet5":          (1, 1, 28, 28),
    "traffic_sign_net": (1, 3, 32, 32),
    "small_resnet":    (1, 3, 32, 32),
    "cifar_wide_kw":   (1, 3, 32, 32),
    "cifar_base_kw":   (1, 3, 32, 32),
    "cifar_deep_kw":   (1, 3, 32, 32),
    "cifar_colt":      (1, 3, 32, 32),
    "resnet8":         (1, 3, 32, 32),
    "alexnet":         (1, 3, 32, 32),
    "kws_cnn":         (1, 1, 49, 10),
    "vgg16":           (1, 3, 32, 32),
}


__all__ = [
    "lenet5",
    "traffic_sign_net",
    "small_resnet",
    "SmallResNet",
    "cifar_wide_kw",
    "cifar_base_kw",
    "cifar_deep_kw",
    "cifar_colt",
    "resnet8",
    "alexnet",
    "kws_cnn",
    "vgg16",
    "PE_LOCK",
    "INPUT_SHAPE",
]
