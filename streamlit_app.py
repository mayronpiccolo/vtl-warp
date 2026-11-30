"""Streamlit front-end for vtl_warp (Streamlit Community Cloud entry point).

Local:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from vtl_warp.pipeline import run_pipeline

MAX_ALPHAS = 4

st.set_page_config(page_title="VTL warp", page_icon="🎤", layout="wide")

try:
    import demucs  # noqa: F401

    HAS_DEMUCS = True
except ImportError:
    HAS_DEMUCS = False

st.title("Vocal-tract-length warp for mixed recordings")
st.markdown(
    """
Separates the vocal line, scales its spectral envelope so every formant moves from
*F* to *α·F* (f0 held fixed), and remixes it with the untouched accompaniment.
**α = 1.00 is the control** (identity resynthesis, same artifact floor as the
treatments) and is always rendered. The table reports the formant shift actually
achieved on the vocal stem, measured with Praat (F1–F3, median of frame-wise ratios
over voiced frames).
"""
)
if not HAS_DEMUCS:
    st.info(
        "This hosted instance runs without a separation model (free tier, no GPU). "
        "Upload either an **isolated voice** or a **mixed recording plus its vocal stem** "
        "separated elsewhere (Demucs, BS-RoFormer, Ultimate Vocal Remover). "
        "The CLI in the repository runs separation locally.",
        icon="ℹ️",
    )


def parse_alphas(text: str) -> list[float]:
    vals = []
    for tok in text.replace(";", ",").replace(" ", ",").split(","):
        tok = tok.strip()
        if tok:
            vals.append(float(tok))
    vals = sorted(set(round(v, 3) for v in vals))
    if 1.0 not in vals:
        vals.append(1.0)
        vals.sort()
    if len(vals) > MAX_ALPHAS:
        raise ValueError(f"At most {MAX_ALPHAS} alphas (including the 1.00 control) per run.")
    if any(v <= 0.5 or v >= 2.0 for v in vals):
        raise ValueError("Alphas must be between 0.5 and 2.0.")
    return vals


left, right = st.columns([1, 2])

with left:
    audio_file = st.file_uploader("Input recording", type=["wav", "flac", "mp3", "ogg"])
    alphas_text = st.text_input("Alphas (comma-separated, max 4)", "0.85, 1.0, 1.15")
    mode = st.radio(
        "Input type",
        ["Isolated voice (no separation needed)", "Mixed recording + pre-separated vocal stem"]
        + (["Mixed recording (separate here with Demucs)"] if HAS_DEMUCS else []),
    )
    stem_file = None
    if mode.startswith("Mixed recording + "):
        stem_file = st.file_uploader("Vocal stem (same length as the recording)", type=["wav", "flac", "mp3", "ogg"])
    preserve_energy = st.checkbox("Hold per-frame envelope energy constant", True)
    max_formant = st.number_input("Praat formant ceiling (Hz): 5000 male, 5500 female", 3000, 8000, 5500, 100)
    run = st.button("Run", type="primary", use_container_width=True)

with right:
    if run:
        if audio_file is None:
            st.error("Upload an audio file first.")
            st.stop()
        if mode.startswith("Mixed recording + ") and stem_file is None:
            st.error("Upload the vocal stem, or choose the isolated-voice input type.")
            st.stop()
        try:
            alphas = parse_alphas(alphas_text)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        work = Path(tempfile.mkdtemp(prefix="vtl_"))
        src = work / Path(audio_file.name).name
        src.write_bytes(audio_file.getbuffer())
        vocal_path = None
        if mode.startswith("Isolated"):
            vocal_path = src
        elif stem_file is not None:
            vocal_path = work / ("stem_" + Path(stem_file.name).name)
            vocal_path.write_bytes(stem_file.getbuffer())

        status = st.status("Running…", expanded=True)
        try:
            res = run_pipeline(
                src,
                work / "out",
                alphas=alphas,
                vocal_path=vocal_path,
                acc_path=None,
                preserve_energy=preserve_energy,
                max_formant_hz=float(max_formant),
                run_check=True,
                progress=lambda m: status.write(m),
            )
        except Exception as e:  # surface the message rather than a traceback
            status.update(label="Failed", state="error")
            st.error(str(e))
            shutil.rmtree(work, ignore_errors=True)
            st.stop()
        status.update(label="Done", state="complete", expanded=False)

        qc = res.qc
        st.markdown(
            f"**Vocal stem:** mean f0 {qc['mean_f0_hz']:.0f} Hz, voiced {100 * qc['voiced_fraction']:.0f}% of frames."
        )
        if qc["high_f0_flag"]:
            st.warning("Mean f0 above 450 Hz: the envelope is sparsely sampled; treat the formant estimates with caution.")

        for a in sorted(res.outputs):
            label = f"α = {a:.2f}" + ("  (control)" if a == 1.0 else "")
            st.markdown(f"**{label}**")
            st.audio(str(res.outputs[a]))

        cols = ["alpha_nominal", "F1_ratio", "F2_ratio", "F3_ratio", "mean_ratio", "alpha_error_pct",
                "F1_before", "F2_before", "F3_before", "f0_before", "f0_after", "frames_compared"]
        df = pd.DataFrame(res.formants)[cols].round(3)
        st.markdown("**Manipulation check** (achieved formant ratios on the vocal stem)")
        st.dataframe(df, use_container_width=True, hide_index=True)

        zip_path = work / f"{res.stem}_vtl_outputs.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted((work / "out").iterdir()):
                z.write(p, p.name)
        c1, c2 = st.columns(2)
        c1.download_button("Download all outputs (zip)", zip_path.read_bytes(), zip_path.name, "application/zip",
                           use_container_width=True)
        c2.download_button("Download vocal stem (wav)", res.vocal_path.read_bytes(), res.vocal_path.name, "audio/wav",
                           use_container_width=True)
    else:
        st.caption("Outputs appear here after you press Run.")
