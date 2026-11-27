"""MFCC front end of the keyword-spotting network (Speech Commands, 1 s at 16 kHz).

The front end of the Hello Edge keyword-spotting models (Zhang et al., 2017,
github.com/ARM-software/ML-KWS-for-MCU), written in torch so that training,
calibration and the framework share one definition: 40 ms Hann windows every
20 ms (49 frames per second of audio), the power spectrum on a 1024-point FFT,
40 triangular mel filters between 20 Hz and 4 kHz, the natural log with a floor
of 1e-6, and the first 10 coefficients of an orthonormal DCT-II. The output of
one clip is a (1, 49, 10) tensor, frames by coefficients.
"""
from __future__ import annotations

import math

import torch

SAMPLE_RATE = 16000
CLIP = 16000
WINDOW = 640
STRIDE = 320
N_FFT = 1024
N_MEL = 40
N_MFCC = 10
F_LO, F_HI = 20.0, 4000.0
LOG_FLOOR = 1e-6
FRAMES = 1 + (CLIP - WINDOW) // STRIDE


def _hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(dtype=torch.float32) -> torch.Tensor:
    """(N_FFT // 2 + 1, N_MEL) triangular filters on the FFT bins."""
    bins = torch.arange(N_FFT // 2 + 1, dtype=torch.float64) * SAMPLE_RATE / N_FFT
    edges = torch.tensor([_mel_to_hz(m) for m in
                          torch.linspace(_hz_to_mel(F_LO), _hz_to_mel(F_HI), N_MEL + 2).tolist()],
                         dtype=torch.float64)
    lo, mid, hi = edges[:-2], edges[1:-1], edges[2:]
    up = (bins[:, None] - lo[None, :]) / (mid - lo)[None, :]
    down = (hi[None, :] - bins[:, None]) / (hi - mid)[None, :]
    return torch.clamp(torch.minimum(up, down), min=0.0).to(dtype)


def dct_matrix(dtype=torch.float32) -> torch.Tensor:
    """(N_MEL, N_MFCC) orthonormal DCT-II."""
    n = torch.arange(N_MEL, dtype=torch.float64)
    k = torch.arange(N_MFCC, dtype=torch.float64)
    m = torch.cos(math.pi / N_MEL * (n[:, None] + 0.5) * k[None, :]) * math.sqrt(2.0 / N_MEL)
    m[:, 0] /= math.sqrt(2.0)
    return m.to(dtype)


class MFCC(torch.nn.Module):
    """Waveforms (B, CLIP) in [-1, 1] -> MFCC (B, 1, FRAMES, N_MFCC)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(WINDOW, periodic=True))
        self.register_buffer("mel", mel_filterbank())
        self.register_buffer("dct", dct_matrix())

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        frames = wav.unfold(-1, WINDOW, STRIDE) * self.window          # (B, FRAMES, WINDOW)
        power = torch.fft.rfft(frames, n=N_FFT).abs() ** 2            # (B, FRAMES, N_FFT/2+1)
        logmel = torch.log(torch.clamp(power @ self.mel, min=LOG_FLOOR))
        return (logmel @ self.dct).unsqueeze(1)
