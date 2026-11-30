"""Audio file IO and resampling helpers."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Load an audio file as float64 array of shape (samples, channels)."""
    x, fs = sf.read(str(path), dtype="float64", always_2d=True)
    return x, int(fs)


def save_audio(path: str | Path, x: np.ndarray, fs: int, subtype: str = "PCM_24") -> None:
    """Save (samples, channels) or (samples,) float array; clips to [-1, 1]."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    peak = np.max(np.abs(x)) if x.size else 0.0
    if peak > 1.0:
        x = x / peak * 0.999
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, fs, subtype=subtype)


def resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    """Polyphase resampling along axis 0; identity when rates match."""
    if fs_in == fs_out:
        return x
    frac = Fraction(fs_out, fs_in).limit_denominator(1000)
    return resample_poly(x, frac.numerator, frac.denominator, axis=0)


def to_mono(x: np.ndarray) -> np.ndarray:
    """(samples, channels) -> (samples,) by channel mean."""
    if x.ndim == 1:
        return x
    return x.mean(axis=1)


def match_length(x: np.ndarray, n: int) -> np.ndarray:
    """Trim or zero-pad along axis 0 to exactly n samples."""
    if x.shape[0] == n:
        return x
    if x.shape[0] > n:
        return x[:n]
    pad = [(0, n - x.shape[0])] + [(0, 0)] * (x.ndim - 1)
    return np.pad(x, pad)
