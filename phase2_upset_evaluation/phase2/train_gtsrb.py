"""Train the float-twin on GTSRB (M0; runs on Speed, not locally).

Produces the checkpoint that Stage 2 loads. The library masks are
weight-independent (they encode the spatial fault topology, not values), so a
plain float CNN trained on GTSRB is sufficient — no quantization-aware
training. The script is model-agnostic: it imports the architecture via
``--model-module`` (``mod:Callable`` -> nn.Sequential), so a second CNN only
needs a new module, not a code change (constraint #1).

It is deterministic (seeded), fails loud if the target accuracy is missed, and
writes a sha256+accuracy manifest next to the checkpoint. The dataset
auto-downloads via torchvision on first run; nothing is bundled in the repo.

NOT run locally (no GTSRB data on the Mac); authored to the M0 spec and
executed on Speed (`speed/train_gtsrb.sh`).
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

# GTSRB per-channel stats (legacy tree, verified on the train split).
MEAN = (0.3337, 0.3064, 0.3171)
STD = (0.2672, 0.2564, 0.2629)


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arch_signature(model: nn.Sequential) -> list[tuple[int, str, list[int]]]:
    """(seq_idx, type_name, weight_shape) for every Conv2d/Linear, in order.

    Recorded in the checkpoint, so a later run can check it against the
    ``--model-module`` and so the float-twin and library ``layer_idx`` ordinals stay
    consistent across phases.
    """
    sig: list[tuple[int, str, list[int]]] = []
    for i, m in enumerate(model.children()):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            sig.append((i, type(m).__name__, list(m.weight.shape)))
    return sig


def set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model(model_module: str) -> nn.Sequential:
    if ":" not in model_module:
        raise ValueError(
            f"--model-module must be 'mod:Callable', got {model_module!r}"
        )
    mod_path, fn_name = model_module.split(":", 1)
    mod = importlib.import_module(mod_path)
    model = getattr(mod, fn_name)()
    if not isinstance(model, nn.Sequential):
        raise TypeError(
            "Phase 2 expects nn.Sequential for layer_idx split, got "
            f"{type(model).__name__}"
        )
    return model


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
    model: nn.Sequential, loader: DataLoader, target_layer_idx: int,
    device: str, n_batches: int = 2,
) -> torch.Tensor:
    """Capture the pre-activation output of the ``target_layer_idx``-th Conv/FC.

    Walks the Sequential, forward-hooks the target Conv/Linear, runs a few
    batches, and returns the stacked activations (for the |z| magnitude probe
    that justifies eps=0.5 in quantization_note.md).
    """
    gemm_positions = [
        i for i, m in enumerate(model.children())
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]
    pos = gemm_positions[target_layer_idx]
    target = list(model.children())[pos]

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
    p = argparse.ArgumentParser(prog="phase2.train_gtsrb")
    p.add_argument("--model-module", required=True)
    p.add_argument("--data-root", default=os.environ.get(
        "FRAMEWORK_DATA_ROOT",
        f"/speed-scratch/{os.environ.get('USER', 'user')}/"
        "Framework_thesis/data",
    ))
    p.add_argument("--ckpt-out", default=None)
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
    p.add_argument("--no-normalize", action="store_true")
    return p


def main(argv=None) -> int:
    import torchvision
    import torchvision.transforms as T

    args = build_parser().parse_args(argv)
    set_determinism(args.seed)

    model = load_model(args.model_module)
    name = args.model_module.split(":", 1)[1]
    ckpt_out = args.ckpt_out or (
        f"/speed-scratch/{os.environ.get('USER', 'user')}/"
        f"Framework_thesis/ckpts/{name}_gtsrb.pt"
    )

    tf_train_steps = [
        T.Resize((32, 32)), T.RandomRotation(15),
        T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(),
    ]
    tf_val_steps = [T.Resize((32, 32)), T.ToTensor()]
    if not args.no_normalize:
        tf_train_steps.append(T.Normalize(MEAN, STD))
        tf_val_steps.append(T.Normalize(MEAN, STD))
    train_tf = T.Compose(tf_train_steps)
    val_tf = T.Compose(tf_val_steps)

    train_full = torchvision.datasets.GTSRB(
        root=args.data_root, split="train", download=True, transform=train_tf,
    )
    test_set = torchvision.datasets.GTSRB(
        root=args.data_root, split="test", download=True, transform=val_tf,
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
        print(f"epoch {epoch}: val_acc={val_acc:.4f} (best={best_val:.4f})")

    if best_val < args.target_acc:
        raise RuntimeError(
            f"target_acc {args.target_acc} not reached: best_val={best_val:.4f}"
        )

    model.load_state_dict(best_state)
    model.eval()
    test_acc = evaluate(model, test_loader, device)

    acts = probe_layer_idx(model, test_loader, target_layer_idx=1,
                           device=device, n_batches=2)
    actmag_mean = float(acts.abs().mean())
    actmag_p99 = float(torch.quantile(acts.abs().flatten(), 0.99))
    actmag_max = float(acts.abs().max())
    print(
        f"L01 pre-act: mean|z|={actmag_mean:.4f} max|z|={actmag_max:.4f} "
        f"p99|z|={actmag_p99:.4f}"
    )

    ckpt_path = Path(ckpt_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "model_module": args.model_module,
            "arch_signature": arch_signature(model),
            "best_epoch": best_epoch,
            "val_acc": best_val,
            "test_acc": test_acc,
            "normalize": not args.no_normalize,
            "mean": MEAN, "std": STD,
            "seed": args.seed,
        },
        ckpt_path,
    )

    manifest = {
        "ckpt_path": str(ckpt_path),
        "sha256": sha256_file(ckpt_path),
        "val_acc": best_val,
        "test_acc": test_acc,
        "epoch": best_epoch,
        "model_module": args.model_module,
        "arch_signature": arch_signature(model),
        "seed": args.seed,
        "normalize": not args.no_normalize,
        "L01_actmag_mean": actmag_mean,
        "L01_actmag_p99": actmag_p99,
        "L01_actmag_max": actmag_max,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    ckpt_path.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(f"saved checkpoint -> {ckpt_path}")
    print(f"saved manifest   -> {ckpt_path.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
