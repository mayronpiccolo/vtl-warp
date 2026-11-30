"""Command-line entry point.

    python -m vtl_warp.cli --in song.wav --alpha 0.85 1.0 1.15 --out out/
    python -m vtl_warp.cli --in song.wav --vocal song_vocals.wav --acc song_no_vocals.wav
    python -m vtl_warp.cli --in isolated_voice.wav --isolated-vocal --alpha 0.9 1.1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import run_pipeline


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Vocal-tract-length warp of the vocal line in a mixed recording.")
    p.add_argument("--in", dest="inputs", nargs="+", required=True, help="input audio file(s)")
    p.add_argument("--out", default="vtl_out", help="output directory")
    p.add_argument("--alpha", nargs="+", type=float, default=[0.85, 1.0, 1.15],
                   help="formant scale factors; 1.0 (control) is always rendered")
    p.add_argument("--vocal", help="pre-separated vocal stem (skips Demucs); single input only")
    p.add_argument("--acc", help="pre-separated accompaniment; default = input - vocal")
    p.add_argument("--isolated-vocal", action="store_true",
                   help="input is already an isolated voice: skip separation, accompaniment = silence")
    p.add_argument("--separator", default="htdemucs_ft", help="Demucs model name")
    p.add_argument("--no-energy-norm", action="store_true", help="do not hold per-frame envelope energy constant")
    p.add_argument("--max-formant", type=float, default=5500.0, help="Praat formant ceiling (Hz) for the check")
    p.add_argument("--no-check", action="store_true", help="skip the Praat formant measurement")
    args = p.parse_args(argv)

    if (args.vocal or args.isolated_vocal) and len(args.inputs) > 1:
        p.error("--vocal / --isolated-vocal apply to a single input file")

    for inp in args.inputs:
        inp = Path(inp)
        vocal = args.vocal
        acc = args.acc
        if args.isolated_vocal:
            vocal = str(inp)
            acc = None  # pipeline computes input - vocal = silence
        res = run_pipeline(
            inp,
            Path(args.out),
            alphas=args.alpha,
            vocal_path=vocal,
            acc_path=acc,
            preserve_energy=not args.no_energy_norm,
            max_formant_hz=args.max_formant,
            separator=args.separator,
            run_check=not args.no_check,
            progress=lambda m: print(f"[{inp.name}] {m}", file=sys.stderr),
        )
        print(res.summary())
        if res.csv_path:
            print(f"  check table: {res.csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
