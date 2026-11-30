"""Synthetic test material with known formants.

Source-filter voice: a glottal pulse train with -12 dB/oct tilt and vibrato,
through cascaded second-order resonators at textbook vowel formants
(Peterson & Barney 1952 adult male averages), plus a synthetic accompaniment
(sustained triad + pink-ish noise) so the mix/residual logic is exercised.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

# F1-F3 per vowel; F4/F5 fixed at typical adult-male values so Praat's
# 5-formant Burg analysis has real poles to find rather than inventing them.
VOWELS = {
    "a": (730, 1090, 2440, 3300, 4200),
    "i": (270, 2290, 3010, 3400, 4300),
    "u": (300, 870, 2240, 3300, 4200),
    "ae": (660, 1720, 2410, 3300, 4200),
}
BANDWIDTHS = (80, 100, 140, 200, 250)


def resonator(f, bw, fs):
    """Second-order IIR resonator coefficients."""
    r = np.exp(-np.pi * bw / fs)
    theta = 2 * np.pi * f / fs
    a = [1.0, -2 * r * np.cos(theta), r * r]
    b = [1.0 - r]  # roughly unit gain at resonance
    return b, a


def glottal_source(n, fs, f0=120.0, vibrato_hz=5.5, vibrato_cents=25.0):
    t = np.arange(n) / fs
    f0_t = f0 * 2 ** (vibrato_cents / 1200 * np.sin(2 * np.pi * vibrato_hz * t))
    phase = np.cumsum(2 * np.pi * f0_t / fs)
    # Impulse train from phase wraps
    pulses = np.zeros(n)
    wraps = np.where(np.diff(np.mod(phase, 2 * np.pi)) < 0)[0] + 1
    pulses[wraps] = 1.0
    # -12 dB/oct tilt: two first-order lowpasses
    src = lfilter([1.0], [1.0, -0.97], pulses)
    src = lfilter([1.0], [1.0, -0.97], src)
    return src / (np.max(np.abs(src)) + 1e-12)


def synth_vowel(vowel, dur, fs, f0=120.0):
    n = int(dur * fs)
    src = glottal_source(n, fs, f0=f0)
    y = src
    for f, bw in zip(VOWELS[vowel], BANDWIDTHS):
        b, a = resonator(f, bw, fs)
        y = lfilter(b, a, y)
    # Amplitude envelope: 30 ms fades
    fade = int(0.03 * fs)
    env = np.ones(n)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return y * env


def synth_voice(fs=44100, f0=120.0, sequence=("a", "i", "u", "ae"), dur=0.7, gap=0.05):
    parts = []
    for v in sequence:
        parts.append(synth_vowel(v, dur, fs, f0=f0))
        parts.append(np.zeros(int(gap * fs)))
    y = np.concatenate(parts)
    return y / (np.max(np.abs(y)) + 1e-12) * 0.5


def synth_accompaniment(n, fs, root=110.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    chord = sum(np.sin(2 * np.pi * root * r * t) * g for r, g in [(1, 0.5), (1.25, 0.3), (1.5, 0.3), (2, 0.2)])
    # pink-ish noise via one-pole lowpass of white noise
    noise = lfilter([1.0], [1.0, -0.99], rng.standard_normal(n))
    noise /= np.max(np.abs(noise)) + 1e-12
    acc = 0.15 * chord + 0.05 * noise
    return acc


def make_test_mix(fs=44100, f0=120.0):
    """Return (mix, vocal, acc) as (samples, 2) stereo arrays."""
    v = synth_voice(fs, f0=f0)
    a = synth_accompaniment(len(v), fs)
    # vocal slightly left, accompaniment wide
    vocal = np.stack([v * 0.8, v * 0.6], axis=1)
    acc = np.stack([a, np.roll(a, 37)], axis=1)
    return vocal + acc, vocal, acc
