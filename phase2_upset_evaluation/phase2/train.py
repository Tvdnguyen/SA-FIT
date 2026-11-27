"""Train a float twin on any registered dataset (runs on Speed, not locally).

Generalizes :mod:`phase2.train_gtsrb` (which stays as the byte-compatible
GTSRB-only entry point) along the two axes the 3-architecture campaign needs:

  * **dataset** — ``--dataset {gtsrb,mnist,cifar10}`` resolved through
    :data:`phase2.dataset.DATASET_SPECS`, so the *eval* transform used here is
    literally the one :class:`phase2.dataset.TorchvisionImageDataset` uses
    in the assessment. Preprocessing cannot drift between trainer and
    assessment.
  * **architecture** — ``--model-module`` may return any ``nn.Module``, not
    only ``nn.Sequential`` (SmallResNet's float twin is a graph model). The
    architecture signature is collected from ``named_modules()`` registration
    order, which is the same order Phase-1 used to assign ``layer_idx``.

Deterministic (seeded), fails loud if the target accuracy is missed, and writes
a sha256 + accuracy manifest next to the checkpoint. The dataset auto-downloads
via torchvision on first run; nothing is bundled in the repo.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split

from phase2.dataset import DATASET_CHOICES, DATASET_SPECS, build_transform


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arch_signature(model: nn.Module) -> list[tuple[str, str, list[int]]]:
    """(qualified_name, type_name, weight_shape) per Conv2d/Linear, in order.

    ``named_modules()`` yields registration order, which is exactly the order
    Phase-1's profiler assigned ``layer_idx`` ordinals in — so entry ``k`` of
    this list is library ``layer_idx == k``. Recorded in the checkpoint so a
    later run can fail loud on an architecture mismatch.
    """
    return [
        (name, type(m).__name__, list(m.weight.shape))
        for name, m in model.named_modules()
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]


def set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model(model_module: str) -> nn.Module:
    """Import ``mod:Callable`` -> ``nn.Module`` (any topology)."""
    if ":" not in model_module:
        raise ValueError(
            f"--model-module must be 'mod:Callable', got {model_module!r}"
        )
    mod_path, fn_name = model_module.split(":", 1)
    model = getattr(importlib.import_module(mod_path), fn_name)()
    if not isinstance(model, nn.Module):
        raise TypeError(
            f"{model_module}: expected nn.Module, got {type(model).__name__}"
        )
    return model


def build_train_transform(dataset_name: str, *, normalize: bool = True):
    """Training-time transform: the eval transform plus dataset-appropriate
    augmentation inserted *before* ``ToTensor``.

    Augmentation choices are the standard recipes for each benchmark — GTSRB
    signs are never mirrored (a mirrored sign is a different class), MNIST
    digits are never flipped, CIFAR-10 uses the canonical crop+flip pair.
    """
    import torchvision.transforms as T

    spec = DATASET_SPECS[dataset_name]
    aug: list = []
    if dataset_name == "gtsrb":
        aug = [T.RandomRotation(15), T.ColorJitter(0.2, 0.2, 0.2)]
    elif dataset_name == "mnist":
        aug = [T.RandomAffine(degrees=10, translate=(0.1, 0.1))]
    elif dataset_name == "cifar10":
        aug = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()]

    steps: list = []
    if spec.resize is not None:
        steps.append(T.Resize(spec.resize))
    steps.extend(aug)
    steps.append(T.ToTensor())
    if normalize:
        steps.append(T.Normalize(spec.mean, spec.std))
    return T.Compose(steps)


def build_datasets(dataset_name: str, data_root: str, *, normalize: bool):
    """Return ``(train_full, test_set)`` with train-aug / eval transforms."""
    import torchvision

    spec = DATASET_SPECS[dataset_name]
    ctor = getattr(torchvision.datasets, spec.ctor_name)
    train_tf = build_train_transform(dataset_name, normalize=normalize)
    eval_tf = build_transform(spec, normalize=normalize)

    def _kw(split: str) -> dict:
        return ({"split": split} if spec.split_kwarg == "split"
                else {"train": split == "train"})

    train_full = ctor(root=data_root, download=True, transform=train_tf,
                      **_kw("train"))
    test_set = ctor(root=data_root, download=True, transform=eval_tf,
                    **_kw("test"))
    return train_full, test_set


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
    return correct / max(1, total)


def probe_layer_idx(
    model: nn.Module, loader: DataLoader, target_layer_idx: int,
    device: str, n_batches: int = 2,
) -> torch.Tensor:
    """Capture the pre-activation output of the ``target_layer_idx``-th Conv/FC.

    Topology-agnostic: hooks the module at that ordinal in ``named_modules()``
    order (the Phase-1 ``layer_idx`` convention) and runs a few batches. The
    magnitude of this tensor is what makes an eps value physically meaningful,
    so it is recorded in the manifest.
    """
    gemm = [m for _n, m in model.named_modules()
            if isinstance(m, (nn.Conv2d, nn.Linear))]
    if not (0 <= target_layer_idx < len(gemm)):
        raise IndexError(
            f"probe_layer_idx: target_layer_idx={target_layer_idx} out of "
            f"range [0,{len(gemm)})"
        )
    target = gemm[target_layer_idx]

    captured: list[torch.Tensor] = []

    def hook(_module, _inp, out):
        captured.append(out.detach().cpu())

    handle = target.register_forward_hook(hook)
    model.eval()
    try:
        with torch.no_grad():
            for bi, (x, _y) in enumerate(loader):
                model(x.to(device))
                if bi + 1 >= n_batches:
                    break
    finally:
        handle.remove()
    return torch.cat(captured, dim=0)


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="phase2.train")
    p.add_argument("--model-module", required=True)
    p.add_argument("--dataset", choices=DATASET_CHOICES, required=True)
    p.add_argument("--data-root", default=os.environ.get(
        "FRAMEWORK_DATA_ROOT",
        f"/speed-scratch/{os.environ.get('USER', 'user')}/"
        "Framework_thesis/data",
    ))
    p.add_argument("--ckpt-out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lr-patience", type=int, default=5)
    p.add_argument("--lr-factor", type=float, default=0.5)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "cpu")
    p.add_argument("--target-acc", type=float, default=0.95)
    p.add_argument("--probe-layer", type=int, default=1,
                   help="layer_idx whose pre-activation magnitude is recorded")
    p.add_argument("--no-normalize", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    set_determinism(args.seed)

    spec = DATASET_SPECS[args.dataset]
    model = load_model(args.model_module)

    train_full, test_set = build_datasets(
        args.dataset, args.data_root, normalize=not args.no_normalize,
    )
    val_size = int(len(train_full) * args.val_split)
    train_size = len(train_full) - val_size
    train_set, val_set = random_split(
        train_full, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=False,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )

    device = args.device
    model.to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    sched = ReduceLROnPlateau(
        opt, mode="max", factor=args.lr_factor, patience=args.lr_patience,
    )
    crit = nn.CrossEntropyLoss()

    best_val = 0.0
    best_state = None
    best_epoch = -1
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        val_acc = evaluate(model, val_loader, device)
        sched.step(val_acc)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            best_epoch = epoch
        print(f"epoch {epoch}: val_acc={val_acc:.4f} (best={best_val:.4f})",
              flush=True)

    if best_val < args.target_acc:
        raise RuntimeError(
            f"target_acc {args.target_acc} not reached: best_val={best_val:.4f}"
        )

    model.load_state_dict(best_state)
    model.eval()
    test_acc = evaluate(model, test_loader, device)

    acts = probe_layer_idx(model, test_loader, target_layer_idx=args.probe_layer,
                           device=device, n_batches=2)
    actmag_mean = float(acts.abs().mean())
    actmag_p99 = float(torch.quantile(acts.abs().flatten().float(), 0.99))
    actmag_max = float(acts.abs().max())
    print(
        f"L{args.probe_layer:02d} pre-act: mean|z|={actmag_mean:.4f} "
        f"max|z|={actmag_max:.4f} p99|z|={actmag_p99:.4f}"
    )

    ckpt_path = Path(args.ckpt_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "model_module": args.model_module,
            "dataset": args.dataset,
            "arch_signature": arch_signature(model),
            "best_epoch": best_epoch,
            "val_acc": best_val,
            "test_acc": test_acc,
            "normalize": not args.no_normalize,
            "mean": spec.mean, "std": spec.std,
            "input_shape": list(spec.input_shape),
            "num_classes": spec.num_classes,
            "seed": args.seed,
        },
        ckpt_path,
    )

    manifest = {
        "ckpt_path": str(ckpt_path),
        "sha256": sha256_file(ckpt_path),
        "dataset": args.dataset,
        "val_acc": best_val,
        "test_acc": test_acc,
        "epoch": best_epoch,
        "model_module": args.model_module,
        "arch_signature": arch_signature(model),
        "seed": args.seed,
        "normalize": not args.no_normalize,
        "input_shape": list(spec.input_shape),
        "num_classes": spec.num_classes,
        "probe_layer": int(args.probe_layer),
        "probe_actmag_mean": actmag_mean,
        "probe_actmag_p99": actmag_p99,
        "probe_actmag_max": actmag_max,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    ckpt_path.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(f"saved checkpoint -> {ckpt_path}")
    print(f"saved manifest   -> {ckpt_path.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
