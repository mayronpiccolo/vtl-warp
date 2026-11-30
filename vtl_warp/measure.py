"""Manipulation check: Praat formant tracking before and after the warp.

The warp is applied to an estimated envelope of a separated stem, so the
achieved formant shift on real recordings will not equal alpha exactly. This
module measures F1-F3 with Praat's Burg algorithm (via parselmouth) on voiced
frames only and reports the achieved ratio per formant, which is what should
be reported alongside the nominal alpha and used to exclude items where
extraction failed.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import parselmouth
from parselmouth.praat import call

from .audio_io import to_mono


@dataclass
class FormantSummary:
    f1_median: float
    f2_median: float
    f3_median: float
    f0_median: float
    voiced_frames: int
    max_formant_hz: float

    def as_dict(self) -> dict:
        return asdict(self)


def measure_formants(
    x: np.ndarray,
    fs: int,
    max_formant_hz: float = 5500.0,
    n_formants: float = 5.0,
    time_step: float = 0.01,
    pitch_floor: float = 60.0,
    pitch_ceiling: float = 1100.0,
    voicing_min_f0: float = 0.0,
) -> FormantSummary:
    """Median F1-F3 over voiced frames of a (samples,) or (samples, channels) signal.

    max_formant_hz: Praat's ceiling; 5000 for adult male voices, 5500 for
    female/child is the usual guidance. When measuring warped audio, scale
    this by alpha (handled by achieved_shift) so formants pushed up are not
    truncated.
    """
    mono = np.ascontiguousarray(to_mono(np.asarray(x, dtype=np.float64)))
    snd = parselmouth.Sound(mono, sampling_frequency=fs)

    pitch = snd.to_pitch(time_step=time_step, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    formant = snd.to_formant_burg(
        time_step=time_step,
        max_number_of_formants=n_formants,
        maximum_formant=max_formant_hz,
        window_length=0.025,
        pre_emphasis_from=50.0,
    )

    times = pitch.xs()
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > max(voicing_min_f0, 0.0)

    f1, f2, f3 = [], [], []
    for t, v in zip(times, voiced):
        if not v:
            continue
        a = call(formant, "Get value at time", 1, t, "Hertz", "Linear")
        b = call(formant, "Get value at time", 2, t, "Hertz", "Linear")
        c = call(formant, "Get value at time", 3, t, "Hertz", "Linear")
        if np.isfinite(a) and np.isfinite(b) and np.isfinite(c):
            f1.append(a)
            f2.append(b)
            f3.append(c)

    def med(v):
        return float(np.median(v)) if v else float("nan")

    return FormantSummary(
        f1_median=med(f1),
        f2_median=med(f2),
        f3_median=med(f3),
        f0_median=med(list(f0[voiced])) if voiced.any() else float("nan"),
        voiced_frames=len(f1),
        max_formant_hz=max_formant_hz,
    )


def formant_tracks(
    x: np.ndarray,
    fs: int,
    max_formant_hz: float = 5500.0,
    n_formants: float = 5.0,
    time_step: float = 0.01,
    pitch_floor: float = 60.0,
    pitch_ceiling: float = 1100.0,
) -> dict:
    """Frame-wise f0 and F1-F3 tracks on a fixed time grid (NaN where unvoiced)."""
    mono = np.ascontiguousarray(to_mono(np.asarray(x, dtype=np.float64)))
    snd = parselmouth.Sound(mono, sampling_frequency=fs)
    pitch = snd.to_pitch(time_step=time_step, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    formant = snd.to_formant_burg(
        time_step=time_step,
        max_number_of_formants=n_formants,
        maximum_formant=max_formant_hz,
        window_length=0.025,
        pre_emphasis_from=50.0,
    )
    times = pitch.xs()
    f0 = pitch.selected_array["frequency"].astype(np.float64)
    voiced = f0 > 0
    F = np.full((len(times), 3), np.nan)
    for i, (t, v) in enumerate(zip(times, voiced)):
        if not v:
            continue
        for j in range(3):
            F[i, j] = call(formant, "Get value at time", j + 1, t, "Hertz", "Linear")
    f0 = np.where(voiced, f0, np.nan)
    return {"times": times, "f0": f0, "F": F}


def achieved_shift(
    before: np.ndarray,
    after: np.ndarray,
    fs: int,
    alpha: float,
    base_max_formant_hz: float = 5500.0,
) -> dict:
    """Achieved F1-F3 ratio (after/before) against the nominal alpha.

    Ratios are computed frame by frame on a shared time grid and summarised
    by the median over frames voiced in both signals. This is robust to the
    vowel content changing over the item, which a file-level median is not
    (a file-level median can land on different vowels before and after).
    """
    ref = formant_tracks(before, fs, max_formant_hz=base_max_formant_hz)
    # Praat's ceiling should track vocal-tract length, i.e. scale with alpha in
    # both directions; a fixed ceiling makes the tracker skip or invent a formant.
    out = formant_tracks(after, fs, max_formant_hz=base_max_formant_hz * alpha)
    n = min(len(ref["times"]), len(out["times"]))
    Fb, Fa = ref["F"][:n], out["F"][:n]
    f0b, f0a = ref["f0"][:n], out["f0"][:n]
    both = np.isfinite(Fb).all(axis=1) & np.isfinite(Fa).all(axis=1)

    def med(v):
        v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else float("nan")

    ratios = Fa[both] / Fb[both]
    row = {
        "alpha_nominal": alpha,
        "F1_before": med(Fb[both, 0]),
        "F2_before": med(Fb[both, 1]),
        "F3_before": med(Fb[both, 2]),
        "F1_after": med(Fa[both, 0]),
        "F2_after": med(Fa[both, 1]),
        "F3_after": med(Fa[both, 2]),
        "F1_ratio": med(ratios[:, 0]) if ratios.size else float("nan"),
        "F2_ratio": med(ratios[:, 1]) if ratios.size else float("nan"),
        "F3_ratio": med(ratios[:, 2]) if ratios.size else float("nan"),
        "f0_before": med(f0b),
        "f0_after": med(f0a),
        "frames_compared": int(both.sum()),
    }
    r = [row["F1_ratio"], row["F2_ratio"], row["F3_ratio"]]
    row["mean_ratio"] = float(np.nanmean(r))
    row["alpha_error_pct"] = 100.0 * (row["mean_ratio"] - alpha) / alpha
    return row
