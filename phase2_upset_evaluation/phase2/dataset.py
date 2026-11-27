"""Test inputs of the networks, model-agnostic.

:class:`TorchvisionImageDataset` wraps a torchvision image-classification
dataset; the concrete datasets are declared in :data:`DATASET_SPECS`
(``gtsrb``, ``mnist``, ``cifar10`` and the others below) and built by
:func:`make_image_dataset`. The torchvision import is **lazy** (inside
``__init__``), so importing this module never pulls torchvision.

:meth:`sample` returns ``(x, y)`` with ``x`` shaped ``(1, *input_shape)`` and
``y`` an ``int`` class index. Sampling is *with replacement* and driven by a
caller-supplied ``numpy.random.Generator``, so a fixed seed reproduces the input
stream. Stage 2 draws from the test inputs that the network classifies
correctly (:meth:`restrict_to_clean_correct`), so a failure is the effect of the
upset alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class DatasetSpec:
    """Everything the pipeline needs to know about one torchvision dataset.

    ``ctor_name`` is the ``torchvision.datasets`` attribute; ``split_kwarg``
    tells the adapter how that class selects the split (GTSRB takes
    ``split="train"|"test"``, MNIST/CIFAR-10 take ``train=True|False``).
    ``resize`` is ``None`` when the native resolution already matches the
    model's input shape (MNIST 28x28, CIFAR-10 32x32); GTSRB images vary in
    size and must be resized to 32x32.

    ``mean``/``std`` MUST match what the float twin was trained with
    (``phase2.train``), otherwise the clean forward ``z = F1(x)`` lands in a
    different activation domain than the checkpoint expects and every failure
    rate is measured against the wrong scale.
    """

    ctor_name: str
    split_kwarg: str            # "split" (GTSRB) | "train" (MNIST/CIFAR-10)
    mean: Tuple[float, ...]
    std: Tuple[float, ...]
    input_shape: Tuple[int, int, int]
    num_classes: int
    resize: Optional[Tuple[int, int]] = None


DATASET_SPECS: dict[str, DatasetSpec] = {
    # GTSRB per-channel stats (legacy tree, verified on the train split).
    "gtsrb": DatasetSpec(
        ctor_name="GTSRB", split_kwarg="split",
        mean=(0.3337, 0.3064, 0.3171), std=(0.2672, 0.2564, 0.2629),
        input_shape=(3, 32, 32), num_classes=43, resize=(32, 32),
    ),
    "mnist": DatasetSpec(
        ctor_name="MNIST", split_kwarg="train",
        mean=(0.1307,), std=(0.3081,),
        input_shape=(1, 28, 28), num_classes=10, resize=None,
    ),
    "cifar10": DatasetSpec(
        ctor_name="CIFAR10", split_kwarg="train",
        mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616),
        input_shape=(3, 32, 32), num_classes=10, resize=None,
    ),
    # The OVAL21 networks (VNN-COMP 2021) were trained on this transform.
    "cifar10_oval": DatasetSpec(
        ctor_name="CIFAR10", split_kwarg="train",
        mean=(0.485, 0.456, 0.406), std=(0.225, 0.225, 0.225),
        input_shape=(3, 32, 32), num_classes=10, resize=None,
    ),
    # The COLT network of the VNN-COMP cifar2020 benchmark (its specs_from_seed.sh).
    "cifar10_colt": DatasetSpec(
        ctor_name="CIFAR10", split_kwarg="train",
        mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010),
        input_shape=(3, 32, 32), num_classes=10, resize=None,
    ),
    # Speech Commands v0.02, 12 classes, MFCC of phase2.kws_features precomputed by
    # tools_local/seuline/kws_data.py; the MFCC enter the network unnormalized.
    "speech_commands": DatasetSpec(
        ctor_name="SpeechCommandsMFCC", split_kwarg="split",
        mean=(0.0,), std=(1.0,),
        input_shape=(1, 49, 10), num_classes=12, resize=None,
    ),
}

DATASET_CHOICES = tuple(DATASET_SPECS)


def build_transform(spec: DatasetSpec, *, normalize: bool = True):
    """Compose the eval-time transform for ``spec`` (lazy torchvision import).

    Shared by :class:`TorchvisionImageDataset` and :mod:`phase2.train` so the
    assessment and the trainer never drift on preprocessing.
    """
    import torchvision.transforms as T

    steps = []
    if spec.resize is not None:
        steps.append(T.Resize(spec.resize))
    steps.append(T.ToTensor())
    if normalize:
        steps.append(T.Normalize(spec.mean, spec.std))
    return T.Compose(steps)


class TorchvisionImageDataset:
    """Real image-classification inputs via torchvision (lazy import).

    Mirrors the normalization the float twin was trained with so the clean
    forward ``z = F1(x)`` matches the checkpoint's activation domain. The
    torchvision import lives inside ``__init__`` so importing this module never
    requires torchvision.

    The label is the dataset's ground-truth class, not a model argmax.
    """

    # Subclasses may pin a dataset name; otherwise it is a constructor arg.
    DATASET_NAME: Optional[str] = None

    def __init__(
        self,
        data_root: str,
        *,
        dataset_name: Optional[str] = None,
        split: str = "test",
        normalize: bool = True,
        device: torch.device | str = "cpu",
        download: bool = True,
    ) -> None:
        # Lazy import: importing phase2.dataset must not need torchvision.
        import torchvision

        name = dataset_name or self.DATASET_NAME
        if name is None:
            raise ValueError(
                "TorchvisionImageDataset: dataset_name is required (one of "
                f"{DATASET_CHOICES})"
            )
        if name not in DATASET_SPECS:
            raise ValueError(
                f"TorchvisionImageDataset: unknown dataset {name!r}; known: "
                f"{DATASET_CHOICES}"
            )
        if split not in ("train", "test"):
            raise ValueError(
                f"{type(self).__name__}: split must be 'train' or 'test', got "
                f"{split!r}"
            )

        spec = DATASET_SPECS[name]
        transform = build_transform(spec, normalize=normalize)
        ctor = getattr(torchvision.datasets, spec.ctor_name)
        split_kw = (
            {"split": split} if spec.split_kwarg == "split"
            else {"train": split == "train"}
        )
        self._ds = ctor(
            root=data_root, download=download, transform=transform, **split_kw,
        )
        self.spec = spec
        self.dataset_name = name
        self._device = torch.device(device)
        self._n = len(self._ds)
        if self._n == 0:
            raise RuntimeError(
                f"{type(self).__name__}: empty dataset at {data_root!r} "
                f"split={split!r}"
            )
        # None => sample from the full split. Set by restrict_to_clean_correct
        # to the correctly-classified indices.
        self._indices: np.ndarray | None = None

    def sample(self, rng: np.random.Generator) -> Tuple[Tensor, int]:
        """Draw one ``(x, y)`` pair; ``x`` is batched ``(1, *input_shape)``.

        When :meth:`restrict_to_clean_correct` has been applied, draws only from
        the clean-correct index subset; otherwise from the full split.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                f"{type(self).__name__}.sample: rng must be a "
                "numpy.random.Generator"
            )
        if self._indices is not None:
            idx = int(self._indices[int(rng.integers(0, len(self._indices)))])
        else:
            idx = int(rng.integers(0, self._n))
        img, label = self._ds[idx]
        x = img.unsqueeze(0).to(self._device, dtype=torch.float32)
        return x, int(label)

    def restrict_to_clean_correct(
        self, model: nn.Module, *, batch_size: int = 256,
    ) -> dict:
        """Keep only samples the model classifies correctly with NO fault.

        An input the network already gets wrong fails with or without an upset,
        so drawing only clean-correct inputs makes a failure the effect of the
        upset alone.

        ``model`` must be the FULL forward ``F2(F1(.))``. Runs it over the whole
        split once (deterministic — no RNG), records
        the correctly-classified indices, and restricts :meth:`sample` to them.
        Fails loud if the model classifies nothing correctly.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                "restrict_to_clean_correct: model must be nn.Module (the full "
                "F2(F1(.)) forward), got " + type(model).__name__
            )
        was_training = model.training
        model.eval()
        correct: list[int] = []
        try:
            with torch.no_grad():
                for start in range(0, self._n, batch_size):
                    end = min(start + batch_size, self._n)
                    imgs, labels = [], []
                    for i in range(start, end):
                        img, label = self._ds[i]
                        imgs.append(img)
                        labels.append(int(label))
                    batch = torch.stack(imgs).to(
                        self._device, dtype=torch.float32
                    )
                    preds = model(batch).argmax(dim=1).cpu().tolist()
                    for i, p, lab in zip(range(start, end), preds, labels):
                        if int(p) == lab:
                            correct.append(i)
        finally:
            if was_training:
                model.train()
        if not correct:
            raise RuntimeError(
                f"restrict_to_clean_correct: model classifies 0/{self._n} "
                "correctly — cannot condition on clean-correct inputs (wrong "
                "checkpoint or preprocessing?)."
            )
        self._indices = np.asarray(correct, dtype=np.int64)
        return {
            "n_total": int(self._n),
            "n_correct": int(len(correct)),
            "accuracy": float(len(correct) / self._n),
        }


class GTSRBDataset(TorchvisionImageDataset):
    """GTSRB (43 classes, 3x32x32) — the TrafficSignNet campaign's dataset.

    Kept as a named class so every existing call site and manifest string stays
    byte-compatible with the runs already on disk.
    """

    DATASET_NAME = "gtsrb"
    MEAN = DATASET_SPECS["gtsrb"].mean
    STD = DATASET_SPECS["gtsrb"].std


class MNISTDataset(TorchvisionImageDataset):
    """MNIST (10 classes, 1x28x28) — LeNet-5's dataset."""

    DATASET_NAME = "mnist"
    MEAN = DATASET_SPECS["mnist"].mean
    STD = DATASET_SPECS["mnist"].std


class CIFAR10Dataset(TorchvisionImageDataset):
    """CIFAR-10 (10 classes, 3x32x32) — SmallResNet's dataset."""

    DATASET_NAME = "cifar10"
    MEAN = DATASET_SPECS["cifar10"].mean
    STD = DATASET_SPECS["cifar10"].std


class CIFAR10OvalDataset(TorchvisionImageDataset):
    """CIFAR-10 under the OVAL21 normalization — cifar_wide_kw's dataset."""

    DATASET_NAME = "cifar10_oval"
    MEAN = DATASET_SPECS["cifar10_oval"].mean
    STD = DATASET_SPECS["cifar10_oval"].std


class CIFAR10ColtDataset(TorchvisionImageDataset):
    """CIFAR-10 under the normalization of the VNN-COMP cifar2020 COLT network — cifar_colt's dataset."""

    DATASET_NAME = "cifar10_colt"
    MEAN = DATASET_SPECS["cifar10_colt"].mean
    STD = DATASET_SPECS["cifar10_colt"].std


class SpeechCommandsMFCCDataset(TorchvisionImageDataset):
    """Speech Commands v0.02 keyword spotting (12 classes, MFCC 1x49x10).

    Reads ``<data_root>/speech_commands_mfcc/<split>.pt`` (``{"x": (N, 1, 49, 10),
    "y": (N,)}``, written by tools_local/seuline/kws_data.py); the test split is
    the dataset's own 12-class test set. Sampling and the clean-correct
    restriction are those of the image datasets.
    """

    DATASET_NAME = "speech_commands"

    def __init__(self, data_root: str, *, dataset_name: Optional[str] = None, split: str = "test",
                 normalize: bool = True, device: torch.device | str = "cpu", download: bool = True) -> None:
        if split not in ("train", "test"):
            raise ValueError(f"{type(self).__name__}: split must be 'train' or 'test', got {split!r}")
        path = Path(data_root) / "speech_commands_mfcc" / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path}: run tools_local/seuline/kws_data.py first")
        blob = torch.load(path, map_location="cpu")
        self._ds = torch.utils.data.TensorDataset(blob["x"].float(), blob["y"].long())
        self.spec = DATASET_SPECS["speech_commands"]
        self.dataset_name = "speech_commands"
        self._device = torch.device(device)
        self._n = len(self._ds)
        if self._n == 0:
            raise RuntimeError(f"{type(self).__name__}: empty split {split!r} at {path}")
        self._indices = None


_DATASET_CLASSES: dict[str, type[TorchvisionImageDataset]] = {
    "gtsrb": GTSRBDataset,
    "mnist": MNISTDataset,
    "cifar10": CIFAR10Dataset,
    "cifar10_oval": CIFAR10OvalDataset,
    "cifar10_colt": CIFAR10ColtDataset,
    "speech_commands": SpeechCommandsMFCCDataset,
}


def make_image_dataset(
    dataset_name: str,
    data_root: str,
    *,
    split: str = "test",
    normalize: bool = True,
    device: torch.device | str = "cpu",
) -> TorchvisionImageDataset:
    """Registry entry point: name -> instantiated torchvision dataset wrapper.

    The single place the Phase-2 drivers resolve ``--dataset-name``; adding a
    fourth dataset means one :data:`DATASET_SPECS` row, not a driver change.
    """
    if dataset_name not in _DATASET_CLASSES:
        raise ValueError(
            f"make_image_dataset: unknown dataset {dataset_name!r}; known: "
            f"{DATASET_CHOICES}"
        )
    return _DATASET_CLASSES[dataset_name](
        data_root, split=split, normalize=normalize, device=device,
    )


def image_index(u_img: np.ndarray, n_img: int) -> np.ndarray:
    """Index into a pool of ``n_img`` images for uniform draws ``u_img`` in [0, 1)."""
    return np.minimum((u_img * n_img).astype(np.int64), n_img - 1)
