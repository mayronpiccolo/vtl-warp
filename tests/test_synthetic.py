"""Verify that the warp moves formants by alpha and that the remix logic holds.

Run:  python -m pytest tests/ -q      or      python tests/test_synthetic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.synth_voice import make_test_mix  # noqa: E402
from vtl_warp.audio_io import save_audio  # noqa: E402
from vtl_warp.pipeline import run_pipeline  # noqa: E402

FS = 44100
TOL_PCT = 5.0  # achieved mean F1-F3 ratio must be within this % of alpha


def _run(tmp: Path):
    mix, vocal, acc = make_test_mix(FS)
    save_audio(tmp / "synth_mix.wav", mix, FS)
    save_audio(tmp / "synth_vocal.wav", vocal, FS)
    save_audio(tmp / "synth_acc.wav", acc, FS)
    res = run_pipeline(
        tmp / "synth_mix.wav",
        tmp / "out",
        alphas=[0.85, 1.0, 1.15],
        vocal_path=tmp / "synth_vocal.wav",
        acc_path=tmp / "synth_acc.wav",
        max_formant_hz=5000.0,
    )
    return res


def test_achieved_shift_matches_alpha(tmp_path):
    res = _run(tmp_path)
    for row in res.formants:
        a = row["alpha_nominal"]
        assert abs(row["alpha_error_pct"]) < TOL_PCT, (a, row)
        # f0 must not move
        assert abs(row["f0_after"] / row["f0_before"] - 1) < 0.03, row


def test_control_is_identity_resynthesis(tmp_path):
    res = _run(tmp_path)
    ctrl = [r for r in res.formants if r["alpha_nominal"] == 1.0][0]
    assert abs(ctrl["mean_ratio"] - 1.0) < 0.03


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        res = _run(Path(d))
        print(res.summary())
        ok = all(abs(r["alpha_error_pct"]) < TOL_PCT for r in res.formants)
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
