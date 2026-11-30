**Live app:** <https://vtl-warp.streamlit.app> · **Repo:** <https://github.com/mayronpiccolo/vtl-warp>

# vtl_warp — vocal-tract-length warp of the vocal line in mixed recordings

Separates the vocal from a real, mixed music recording, scales its spectral
envelope so that every formant moves from *F* to *α·F* while f0 is held fixed
(the acoustic signature of a vocal tract 1/α as long), and remixes it with the
untouched accompaniment. Designed for stimulus generation in perception
experiments, so it also renders the correct control condition and reports the
formant shift actually achieved.

## What it does, step by step

1. **Separation** — Demucs (`htdemucs_ft`) extracts the vocal stem. The
   accompaniment is defined as the *residual* `mix − vocal`, so
   `vocal + accompaniment` reproduces the original sample-for-sample and nothing
   that is not manipulated is ever degraded.
2. **WORLD decomposition** of the vocal stem: f0 (Harvest + StoneMask),
   spectral envelope (CheapTrick, designed to be f0-independent), aperiodicity
   (D4C). f0 is estimated once on the mono downmix and shared across channels so
   the vocal's stereo image survives resynthesis.
3. **Warp** — the envelope and aperiodicity are resampled along the frequency
   axis by α (log-power interpolation for the envelope). Per-frame envelope
   energy is held constant by default so the warp does not double as a loudness
   change.
4. **Resynthesis and remix** — WORLD synthesis of the warped vocal, added back
   to the residual accompaniment.
5. **Control** — α = 1.00 (identity resynthesis + accompaniment) is always
   rendered. WORLD is not bit-transparent, so the control must share the
   treatments' artifact floor; the original recording is *not* the control.
6. **Manipulation check** — Praat (via parselmouth) tracks F1–F3 on the vocal
   stem before and after; the report gives the median of frame-wise ratios over
   voiced frames, per formant, plus the error against nominal α. The Praat
   ceiling is scaled by α so the tracker follows the shifted formants.

On a synthetic voice with known formants the achieved shift is within ~2 % of
nominal (`python tests/test_synthetic.py`). On real separated stems expect
larger deviations; report the achieved values, and exclude items the check
flags.

## Known limits on real recordings

- **Reverb / doubling** smear the envelope: formant *positions* survive,
  bandwidths do not. A dereverberation pass before WORLD (e.g. WPE) helps at
  some cost in naturalness; if used, apply it to every item including controls.
- **High f0** (mean above ~450 Hz: soprano, belting) samples the envelope too
  sparsely for a trustworthy formant estimate. The app flags these items.
- **Backing vocals / harmonies** live in the vocal stem and are warped with the
  lead.
- Separation quality varies by item; log it (the app zips the stem so you can
  inspect it) and consider using it as a covariate.

## Run locally

```bash
pip install -r requirements-local.txt   # includes demucs (pulls in torch) and gradio
streamlit run streamlit_app.py           # web UI
python app.py                            # alternative Gradio UI

# or the CLI
python -m vtl_warp.cli --in song.wav --alpha 0.85 1.0 1.15 --out out/
python -m vtl_warp.cli --in voice.wav --isolated-vocal --alpha 0.9 1.1
python -m vtl_warp.cli --in song.wav --vocal song_vocals.wav --acc song_no_vocals.wav
```

Outputs per item: `<name>_vocal.wav`, `<name>_acc.wav`,
`<name>_alpha0.85.wav`, `<name>_alpha1.00.wav` (control),
`<name>_alpha1.15.wav`, `<name>_formants.csv`, `<name>_qc.json`.

## Hosted version (Streamlit Community Cloud)

The free hosted instance runs the WORLD warp and the Praat check but not
Demucs (no GPU, ~1 GB RAM). It accepts an isolated voice, or a mixed recording
plus a vocal stem separated elsewhere (Demucs locally, BS-RoFormer, Ultimate
Vocal Remover). The app detects whether `demucs` is importable and offers
in-app separation only when it is.

Deploy: push this repo to GitHub, go to <https://share.streamlit.io>, sign in
with GitHub, **New app**, pick the repo, main file `streamlit_app.py`. Python
3.12 under Advanced settings. `requirements.txt` and `packages.txt` are read
automatically; `pyworld` compiles from source on first build (a few minutes).

Embed on your own website:

```html
<iframe src="https://vtl-warp.streamlit.app/?embed=true"
        width="100%" height="1000" style="border:none;"></iframe>
```

Free-tier apps sleep after inactivity; the first visit after that takes a
minute to wake.

## Upgrade paths

- **Better separation**: BS-RoFormer vocal models lead the vocal-separation
  benchmarks. The `audio-separator` package exposes them with auto-downloaded
  weights; add a function with the same signature as
  `separate_vocals_demucs` in `vtl_warp/separate.py`.
- **Independent F1/F2 edits**: possible via LPC pole relocation, but drifts out
  of the plausible vowel space quickly and loses the single-parameter
  vocal-tract-length interpretation; not implemented.
- **Dereverberation**: `nara_wpe` before `world_analyze` in `pipeline.py`.

## Layout

```
streamlit_app.py        Streamlit UI (Community Cloud entry point)
app.py                  Gradio UI (local alternative)
requirements.txt        hosted deps (no demucs); requirements-local.txt adds demucs + gradio
vtl_warp/
  audio_io.py           load/save/resample
  separate.py           Demucs vocal separation + residual accompaniment
  warp.py               WORLD analysis, envelope warp, synthesis
  measure.py            Praat formant tracks and achieved-shift report
  pipeline.py           end-to-end run on one file
  cli.py                command line
tests/
  synth_voice.py        source-filter synthetic voice with known formants
  test_synthetic.py     verifies achieved shift ≈ alpha, f0 unchanged, control ≈ identity
```
