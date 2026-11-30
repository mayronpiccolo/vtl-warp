"""End-to-end pipeline: separate -> warp vocal at several alphas -> remix -> check.

Outputs for input ``song.wav`` and alphas [0.85, 1.0, 1.15]:

    song_vocal.wav          separated vocal stem (reference for the check)
    song_acc.wav            accompaniment residual (mix - vocal)
    song_alpha0.85.wav      warped vocal + accompaniment
    song_alpha1.00.wav      CONTROL: identity resynthesis + accompaniment
    song_alpha1.15.wav
    song_formants.csv       achieved F1-F3 shift per alpha, plus QC flags
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio_io import load_audio, save_audio, resample, match_length
from .warp import warp_vocal, world_analyze
from .measure import achieved_shift

# Above this mean f0, harmonics sample the envelope too sparsely for the
# formant estimate to be trusted (soprano / belting range).
HIGH_F0_FLAG_HZ = 450.0


@dataclass
class PipelineResult:
    stem: str
    fs: int
    out_dir: Path
    vocal_path: Path
    acc_path: Path
    outputs: dict[float, Path] = field(default_factory=dict)
    formants: list[dict] = field(default_factory=list)
    csv_path: Path | None = None
    qc: dict = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"{self.stem} @ {self.fs} Hz"]
        lines.append(
            f"  vocal mean f0 = {self.qc.get('mean_f0_hz', float('nan')):.0f} Hz, "
            f"voiced = {100 * self.qc.get('voiced_fraction', 0):.0f}%"
            + ("  [FLAG: high f0, formant estimate unreliable]" if self.qc.get("high_f0_flag") else "")
        )
        for row in self.formants:
            lines.append(
                f"  alpha {row['alpha_nominal']:.2f}: achieved F1/F2/F3 ratio = "
                f"{row['F1_ratio']:.3f}/{row['F2_ratio']:.3f}/{row['F3_ratio']:.3f} "
                f"(mean {row['mean_ratio']:.3f}, error {row['alpha_error_pct']:+.1f}%)"
            )
        return "\n".join(lines)


def _parse_alphas(alphas) -> list[float]:
    vals = sorted({round(float(a), 4) for a in alphas})
    if not vals:
        raise ValueError("at least one alpha is required")
    if 1.0 not in vals:
        vals.append(1.0)  # always render the control
        vals.sort()
    return vals


def run_pipeline(
    input_path: str | Path,
    out_dir: str | Path,
    alphas=(0.85, 1.0, 1.15),
    vocal_path: str | Path | None = None,
    acc_path: str | Path | None = None,
    preserve_energy: bool = True,
    max_formant_hz: float = 5500.0,
    separator: str = "htdemucs_ft",
    run_check: bool = True,
    progress=None,
) -> PipelineResult:
    """Run the full pipeline on one file.

    If ``vocal_path`` is given, separation is skipped and that file is used as
    the vocal stem; ``acc_path`` is the accompaniment (if omitted, it is
    computed as input - vocal when lengths match, else treated as silent, i.e.
    the input is an isolated vocal).
    """
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    alphas = _parse_alphas(alphas)

    def report(msg):
        if progress is not None:
            progress(msg)

    mix, fs = load_audio(input_path)

    # --- 1. Separation ----------------------------------------------------
    if vocal_path is not None:
        report("Loading pre-separated vocal stem")
        vocal, fs_v = load_audio(vocal_path)
        vocal = resample(vocal, fs_v, fs)
        vocal = match_length(vocal, mix.shape[0])
        if vocal.shape[1] != mix.shape[1]:
            vocal = np.repeat(vocal.mean(axis=1, keepdims=True), mix.shape[1], axis=1)
        if acc_path is not None:
            acc, fs_a = load_audio(acc_path)
            acc = match_length(resample(acc, fs_a, fs), mix.shape[0])
            if acc.shape[1] != mix.shape[1]:
                acc = np.repeat(acc.mean(axis=1, keepdims=True), mix.shape[1], axis=1)
        else:
            acc = mix - vocal
    else:
        report(f"Separating vocals with {separator}")
        from .separate import separate_vocals_demucs

        vocal, acc, fs = separate_vocals_demucs(mix, fs, model_name=separator)
        mix = vocal + acc

    vocal_out = out_dir / f"{stem}_vocal.wav"
    acc_out = out_dir / f"{stem}_acc.wav"
    save_audio(vocal_out, vocal, fs)
    save_audio(acc_out, acc, fs)

    # --- 2. WORLD analysis (once) ----------------------------------------
    report("WORLD analysis of the vocal stem")
    params = world_analyze(vocal, fs)
    qc = {
        "mean_f0_hz": params.mean_f0_voiced,
        "voiced_fraction": params.voiced_fraction,
        "high_f0_flag": params.mean_f0_voiced > HIGH_F0_FLAG_HZ,
        "fs": fs,
        "channels": params.n_channels,
        "preserve_energy": preserve_energy,
    }

    result = PipelineResult(stem=stem, fs=fs, out_dir=out_dir, vocal_path=vocal_out, acc_path=acc_out, qc=qc)

    # --- 3. Warp, remix, check per alpha ---------------------------------
    for a in alphas:
        report(f"Rendering alpha = {a:.2f}")
        y, _ = warp_vocal(vocal, fs, a, preserve_energy=preserve_energy, params=params)
        remix = y + acc
        out_path = out_dir / f"{stem}_alpha{a:.2f}.wav"
        save_audio(out_path, remix, fs)
        result.outputs[a] = out_path

        if run_check:
            row = achieved_shift(vocal, y, fs, a, base_max_formant_hz=max_formant_hz)
            row["item"] = stem
            row["output"] = out_path.name
            result.formants.append(row)

    # --- 4. Write the check table ----------------------------------------
    if run_check and result.formants:
        csv_path = out_dir / f"{stem}_formants.csv"
        keys = ["item", "output"] + [k for k in result.formants[0] if k not in ("item", "output")]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in result.formants:
                w.writerow({k: row.get(k) for k in keys})
        result.csv_path = csv_path

    with open(out_dir / f"{stem}_qc.json", "w") as f:
        json.dump(qc, f, indent=2)

    return result
