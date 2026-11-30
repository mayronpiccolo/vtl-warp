"""WORLD-based vocal-tract-length warp.

The manipulation is a uniform scaling of the spectral envelope along the
frequency axis: every resonance F_i moves to alpha * F_i, which is the
acoustic consequence of scaling vocal-tract length by 1/alpha. f0 is held
fixed so pitch does not move with the envelope.

Why WORLD: CheapTrick's envelope estimate is designed to be independent of
f0 (it smooths across harmonics using the measured f0), which is the property
needed to treat the result as a vocal-tract filter rather than a pattern of
harmonic amplitudes. D4C's aperiodicity gives a separate noise-shaping
component that is warped with the same factor, since breath/consonant noise is
shaped by the same tract.

Stereo handling: f0 is estimated once on the mono downmix and shared across
channels, so WORLD synthesis places glottal pulses identically in L and R and
the stereo image of the vocal survives.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyworld as pw

from .audio_io import to_mono


@dataclass
class WorldParams:
    """WORLD decomposition of a (possibly multichannel) signal."""

    f0: np.ndarray          # (T,) Hz, 0 = unvoiced
    time_axis: np.ndarray   # (T,) seconds
    sp: list[np.ndarray]    # per channel: (T, K) spectral envelope (power)
    ap: list[np.ndarray]    # per channel: (T, K) aperiodicity in [0, 1]
    fs: int
    fft_size: int
    n_samples: int

    @property
    def n_channels(self) -> int:
        return len(self.sp)

    @property
    def voiced_fraction(self) -> float:
        return float(np.mean(self.f0 > 0)) if self.f0.size else 0.0

    @property
    def mean_f0_voiced(self) -> float:
        v = self.f0[self.f0 > 0]
        return float(v.mean()) if v.size else 0.0


def world_analyze(
    x: np.ndarray,
    fs: int,
    frame_period_ms: float = 5.0,
    f0_floor: float = 60.0,
    f0_ceil: float = 1100.0,
) -> WorldParams:
    """Decompose x (samples,) or (samples, channels) with WORLD.

    f0 is estimated with Harvest on the mono downmix and shared across
    channels; envelope and aperiodicity are estimated per channel.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    mono = np.ascontiguousarray(to_mono(x))

    f0, t = pw.harvest(mono, fs, f0_floor=f0_floor, f0_ceil=f0_ceil, frame_period=frame_period_ms)
    f0 = pw.stonemask(mono, f0, t, fs)

    sp_list, ap_list = [], []
    for c in range(x.shape[1]):
        ch = np.ascontiguousarray(x[:, c])
        sp = pw.cheaptrick(ch, f0, t, fs)
        ap = pw.d4c(ch, f0, t, fs)
        sp_list.append(sp)
        ap_list.append(ap)

    fft_size = (sp_list[0].shape[1] - 1) * 2
    return WorldParams(
        f0=f0, time_axis=t, sp=sp_list, ap=ap_list, fs=fs, fft_size=fft_size, n_samples=x.shape[0]
    )


def warp_envelope(
    sp: np.ndarray,
    ap: np.ndarray,
    alpha: float,
    preserve_energy: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale the frequency axis of envelope and aperiodicity by alpha.

    new_sp[f] = sp[f / alpha]  (so a peak at F moves to alpha * F).
    Interpolation is done in the log-power domain for sp and linearly for ap.
    Beyond the source range (alpha < 1 maps high bins past Nyquist) the last
    bin is held, which keeps the roll-off flat rather than inventing content.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    T, K = sp.shape
    k = np.arange(K, dtype=np.float64)
    src = np.clip(k / alpha, 0.0, K - 1)  # source bin for each target bin

    log_sp = np.log(np.maximum(sp, 1e-20))
    new_log_sp = np.empty_like(log_sp)
    new_ap = np.empty_like(ap)
    for i in range(T):
        new_log_sp[i] = np.interp(src, k, log_sp[i])
        new_ap[i] = np.interp(src, k, ap[i])
    new_sp = np.exp(new_log_sp)

    if preserve_energy:
        # Keep per-frame envelope power constant so the warp does not double as
        # a loudness change (warping shifts spectral mass across the axis).
        e_old = sp.sum(axis=1, keepdims=True)
        e_new = new_sp.sum(axis=1, keepdims=True)
        new_sp = new_sp * (e_old / np.maximum(e_new, 1e-20))

    new_ap = np.clip(new_ap, 0.0, 1.0)
    return np.ascontiguousarray(new_sp), np.ascontiguousarray(new_ap)


def world_synthesize(params: WorldParams, sp: list[np.ndarray], ap: list[np.ndarray]) -> np.ndarray:
    """Resynthesize (samples, channels) from shared f0 and per-channel sp/ap."""
    frame_period_ms = float(np.round((params.time_axis[1] - params.time_axis[0]) * 1000, 3)) if params.time_axis.size > 1 else 5.0
    outs = []
    for c in range(params.n_channels):
        y = pw.synthesize(params.f0, sp[c], ap[c], params.fs, frame_period=frame_period_ms)
        outs.append(y)
    y = np.stack(outs, axis=1)
    # Match the original length exactly so the remix sums sample-for-sample.
    if y.shape[0] >= params.n_samples:
        y = y[: params.n_samples]
    else:
        y = np.pad(y, ((0, params.n_samples - y.shape[0]), (0, 0)))
    return y


def warp_vocal(
    x: np.ndarray,
    fs: int,
    alpha: float,
    preserve_energy: bool = True,
    params: WorldParams | None = None,
) -> tuple[np.ndarray, WorldParams]:
    """Warp a vocal signal's spectral envelope by alpha and resynthesize.

    alpha = 1.0 yields the identity resynthesis: the correct control condition,
    because WORLD analysis/synthesis is not bit-transparent and the control
    must share the same artifact floor as the treatments.

    Returns (y, params). Pass params back in to avoid re-analyzing when
    rendering several alphas of the same input.
    """
    if params is None:
        params = world_analyze(x, fs)
    sp_w, ap_w = [], []
    for c in range(params.n_channels):
        s, a = warp_envelope(params.sp[c], params.ap[c], alpha, preserve_energy)
        sp_w.append(s)
        ap_w.append(a)
    y = world_synthesize(params, sp_w, ap_w)
    return y, params
