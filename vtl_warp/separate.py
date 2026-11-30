"""Vocal separation with Demucs, returning the vocal stem and its residual.

Accompaniment is defined as the residual mix - vocals rather than the sum of
the other stems. With that definition vocals + accompaniment reproduces the
original mix sample-for-sample, so nothing that is not manipulated is ever
degraded by separation; only the vocal stem carries separation artifacts.

Demucs is imported lazily so the rest of the package (warp, measurement, the
synthetic test) works without torch installed. On a Hugging Face Space or a
machine with a GPU, ``pip install demucs`` and the model weights download on
first use.

Upgrade path: BS-RoFormer vocal models (via the ``audio-separator`` package or
the MSST repo) currently lead the vocal-separation benchmarks and can be
dropped in by writing another function with the same signature.
"""

from __future__ import annotations

import numpy as np

from .audio_io import resample, match_length

DEMUCS_SR = 44100


def separate_vocals_demucs(
    mix: np.ndarray,
    fs: int,
    model_name: str = "htdemucs_ft",
    device: str | None = None,
    shifts: int = 1,
    overlap: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (vocals, accompaniment, fs) at the model's sample rate (44.1 kHz).

    mix: (samples, channels) float array. Mono input is duplicated to stereo
    for the model and returned as stereo.
    """
    try:
        import torch
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
    except ImportError as e:  # pragma: no cover - depends on environment
        raise ImportError(
            "Demucs is not installed. Run `pip install demucs` (pulls in torch), "
            "or pass pre-separated vocal and accompaniment files instead."
        ) from e

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    x = np.asarray(mix, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = resample(x, fs, DEMUCS_SR).astype(np.float32)

    model = get_model(model_name)
    model.to(device)
    model.eval()

    wav = torch.from_numpy(x.T.copy())  # (channels, samples)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    with torch.no_grad():
        sources = apply_model(
            model, wav[None], device=device, shifts=shifts, split=True, overlap=overlap, progress=False
        )[0]
    sources = sources * std + mean

    idx = model.sources.index("vocals")
    vocals = sources[idx].cpu().numpy().T.astype(np.float64)  # (samples, channels)
    vocals = match_length(vocals, x.shape[0])
    accompaniment = x.astype(np.float64) - vocals
    return vocals, accompaniment, DEMUCS_SR
