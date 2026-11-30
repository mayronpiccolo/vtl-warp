"""Gradio front-end for vtl_warp — deploy to a Hugging Face Space to share.

Local:  python app.py          (then open the printed URL)
Space:  push this folder to a Space with sdk: gradio; see README.md.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

import gradio as gr
import pandas as pd

from vtl_warp.pipeline import run_pipeline

MAX_OUTPUTS = 4

DESCRIPTION = """
# Vocal-tract-length warp for mixed recordings

Separates the vocal line (Demucs), scales its spectral envelope so every formant
moves from *F* to *α·F* (f0 held fixed), and remixes it with the untouched
accompaniment. **α = 1.00 is the control** (identity resynthesis, same artifact
floor as the treatments); it is always rendered.

The table reports the formant shift actually achieved on the separated stem,
measured with Praat (F1–F3, median of frame-wise ratios over voiced frames).
Use it to confirm the manipulation and to exclude items where extraction failed.
"""


def _parse_alphas(text: str) -> list[float]:
    vals = []
    for tok in text.replace(";", ",").replace(" ", ",").split(","):
        tok = tok.strip()
        if tok:
            vals.append(float(tok))
    vals = sorted(set(round(v, 3) for v in vals))
    if 1.0 not in vals:
        vals.append(1.0)
        vals.sort()
    if len(vals) > MAX_OUTPUTS:
        raise gr.Error(f"At most {MAX_OUTPUTS} alphas (including the 1.00 control) per run.")
    if any(v <= 0.5 or v >= 2.0 for v in vals):
        raise gr.Error("Alphas must be between 0.5 and 2.0.")
    return vals


def process(audio_path, alphas_text, isolated_vocal, vocal_stem_path, preserve_energy, max_formant, progress=gr.Progress()):
    if audio_path is None:
        raise gr.Error("Upload an audio file first.")
    alphas = _parse_alphas(alphas_text)

    work = Path(tempfile.mkdtemp(prefix="vtl_"))
    src = work / Path(audio_path).name
    shutil.copy(audio_path, src)
    out_dir = work / "out"

    vocal_path = None
    if isolated_vocal:
        vocal_path = src
    elif vocal_stem_path:
        vocal_path = vocal_stem_path

    def report(msg):
        progress(0, desc=msg)

    try:
        res = run_pipeline(
            src,
            out_dir,
            alphas=alphas,
            vocal_path=vocal_path,
            acc_path=None,
            preserve_energy=preserve_energy,
            max_formant_hz=float(max_formant),
            run_check=True,
            progress=report,
        )
    except ImportError as e:
        raise gr.Error(str(e))

    # Audio outputs, padded to MAX_OUTPUTS
    audio_vals = []
    labels = []
    for a in sorted(res.outputs):
        audio_vals.append(str(res.outputs[a]))
        labels.append(f"α = {a:.2f}" + ("  (control)" if a == 1.0 else ""))
    while len(audio_vals) < MAX_OUTPUTS:
        audio_vals.append(None)
        labels.append("")

    cols = ["alpha_nominal", "F1_ratio", "F2_ratio", "F3_ratio", "mean_ratio", "alpha_error_pct",
            "F1_before", "F2_before", "F3_before", "f0_before", "f0_after", "frames_compared"]
    df = pd.DataFrame(res.formants)[cols].round(3)

    zip_path = work / f"{res.stem}_vtl_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out_dir.iterdir()):
            z.write(p, p.name)

    qc = res.qc
    qc_msg = (
        f"Vocal stem: mean f0 {qc['mean_f0_hz']:.0f} Hz, voiced {100 * qc['voiced_fraction']:.0f}% of frames. "
        + ("⚠️ Mean f0 above 450 Hz: envelope is sparsely sampled, treat formant estimates with caution."
           if qc["high_f0_flag"] else "")
    )

    audio_updates = [gr.Audio(value=v, label=l, visible=v is not None) for v, l in zip(audio_vals, labels)]
    return [*audio_updates, df, str(zip_path), str(res.vocal_path), qc_msg]


with gr.Blocks(title="VTL warp") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column(scale=1):
            audio_in = gr.Audio(label="Input recording (wav/mp3/flac)", type="filepath")
            alphas_in = gr.Textbox(value="0.85, 1.0, 1.15", label="Alphas (comma-separated, max 4)")
            isolated = gr.Checkbox(value=False, label="Input is already an isolated voice (skip separation)")
            vocal_stem = gr.File(label="Optional: pre-separated vocal stem (skips Demucs)", type="filepath")
            energy = gr.Checkbox(value=True, label="Hold per-frame envelope energy constant")
            max_f = gr.Number(value=5500, label="Praat formant ceiling (Hz): 5000 male, 5500 female")
            run = gr.Button("Run", variant="primary")
        with gr.Column(scale=2):
            qc_out = gr.Markdown()
            audio_outs = [gr.Audio(label=f"Output {i + 1}", visible=False) for i in range(MAX_OUTPUTS)]
            table = gr.Dataframe(label="Manipulation check (achieved formant ratios on the vocal stem)")
            with gr.Row():
                zip_out = gr.File(label="All outputs (zip)")
                vocal_out = gr.File(label="Separated vocal stem")

    run.click(
        process,
        inputs=[audio_in, alphas_in, isolated, vocal_stem, energy, max_f],
        outputs=[*audio_outs, table, zip_out, vocal_out, qc_out],
    )

if __name__ == "__main__":
    demo.launch()
