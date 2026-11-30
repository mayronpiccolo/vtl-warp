"""vtl_warp — vocal-tract-length warping of the vocal line in mixed music recordings.

Pipeline: separate vocals (Demucs) -> WORLD decomposition -> uniform frequency
warp of the spectral envelope (F_i -> alpha * F_i, f0 held fixed) -> resynthesis
-> remix with the untouched accompaniment residual -> Praat formant check.
"""

from .warp import warp_vocal, world_analyze, world_synthesize
from .measure import measure_formants, achieved_shift
from .pipeline import run_pipeline

__all__ = [
    "warp_vocal",
    "world_analyze",
    "world_synthesize",
    "measure_formants",
    "achieved_shift",
    "run_pipeline",
]
__version__ = "0.1.0"
