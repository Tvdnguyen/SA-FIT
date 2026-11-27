#!/usr/bin/env python3
"""Speech Commands v0.02 for the 12-class keyword-spotting task, as tensors.

    python kws_data.py --root <speech_commands_v0.02> --test-root <speech_commands_test_set_v0.02> \\
        --out <data>/speech_commands_mfcc

The task of the TensorFlow speech-commands tutorial and the Hello Edge models:
ten keywords (yes, no, up, down, left, right, on, off, stop, go) plus
``_silence_`` and ``_unknown_``. Training and validation clips follow the
dataset's validation_list.txt and testing_list.txt; each of the two sets gets
silence and unknown entries of 10 % of its keyword count, the unknown ones drawn
from the other words (the tutorial's prepare_data_index). The test set is the
dataset's own 12-class test set (speech_commands_test_set_v0.02, 4,890 clips),
the one keyword-spotting benchmarks report.

Writes ``train_wav.pt`` and ``val_wav.pt`` (int16 waveforms, labels; silence is
an all-zero clip), ``noise.pt`` (the background-noise recordings, float), and
``train.pt`` / ``val.pt`` / ``test.pt`` with the MFCC of every clip without
augmentation (``phase2.kws_features``), which the framework reads.
"""
from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
import torch

from phase2.kws_features import CLIP, MFCC

WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
CLASSES = ["_silence_", "_unknown_"] + WORDS
SEED = 20261018


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != 16000:
            raise ValueError(f"{path}: not 16-bit mono 16 kHz")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    out = np.zeros(CLIP, np.int16)
    out[:min(CLIP, x.size)] = x[:CLIP]
    return out


def split_index(root: Path, rng: np.random.Generator) -> dict:
    val = set((root / "validation_list.txt").read_text().split())
    test = set((root / "testing_list.txt").read_text().split())
    sets = {"train": {"words": [], "unknown": []}, "val": {"words": [], "unknown": []}}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for f in sorted(d.glob("*.wav")):
            rel = f"{d.name}/{f.name}"
            if rel in test:
                continue
            part = "val" if rel in val else "train"
            kind = "words" if d.name in WORDS else "unknown"
            sets[part][kind].append((rel, CLASSES.index(d.name) if kind == "words" else 1))
    out = {}
    for part, s in sets.items():
        n = len(s["words"])
        unk = [s["unknown"][i] for i in rng.permutation(len(s["unknown"]))[:math.ceil(n * 0.10)]]
        sil = [(None, 0)] * math.ceil(n * 0.10)
        out[part] = s["words"] + unk + sil
    return out


def mfcc_of(wav: np.ndarray, fe: MFCC) -> torch.Tensor:
    x = torch.from_numpy(wav.astype(np.float32) / 32768.0)
    return torch.cat([fe(x[i:i + 1024]) for i in range(0, x.shape[0], 1024)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--test-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, troot, out = Path(a.root), Path(a.test_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    fe = MFCC()
    meta = {"classes": CLASSES, "seed": SEED, "root": str(root), "test_root": str(troot)}
    idx = split_index(root, rng)
    for part, rows in idx.items():
        wav = np.stack([read_wav(root / r) if r else np.zeros(CLIP, np.int16) for r, _ in rows])
        y = torch.tensor([c for _, c in rows], dtype=torch.int64)
        torch.save({"wav": torch.from_numpy(wav), "y": y, "files": [r for r, _ in rows]}, out / f"{part}_wav.pt")
        torch.save({"x": mfcc_of(wav, fe), "y": y}, out / f"{part}.pt")
        meta[part] = {"clips": len(rows), "per_class": np.bincount(y.numpy(), minlength=len(CLASSES)).tolist()}
    noise = [torch.from_numpy(read_long(f)) for f in sorted((root / "_background_noise_").glob("*.wav"))]
    torch.save(noise, out / "noise.pt")
    meta["noise_clips"] = len(noise)
    rows = [(f, CLASSES.index(d.name)) for d in sorted(troot.iterdir()) if d.is_dir() and d.name in CLASSES
            for f in sorted(d.glob("*.wav"))]
    wav = np.stack([read_wav(f) for f, _ in rows])
    y = torch.tensor([c for _, c in rows], dtype=torch.int64)
    torch.save({"x": mfcc_of(wav, fe), "y": y}, out / "test.pt")
    meta["test"] = {"clips": len(rows), "per_class": np.bincount(y.numpy(), minlength=len(CLASSES)).tolist()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return 0


def read_long(path: Path) -> np.ndarray:
    """A background-noise recording at its full length, in [-1, 1]."""
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != 16000:
            raise ValueError(f"{path}: not 16-bit mono 16 kHz")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


if __name__ == "__main__":
    raise SystemExit(main())
