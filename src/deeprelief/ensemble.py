"""Two-model ensemble: Depth Anything V2 and MiDaS.

Both networks output disparity-like values (larger = nearer) with an arbitrary
scale. MiDaS is aligned to Depth Anything V2 by least squares, then the two are
averaged. On NYU Depth V2 the fusion does not beat Depth Anything V2 alone (see
docs/evaluation.md); it stays available for comparison, not as a default.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .depth import DepthEstimator
from .midas import MiDaSEstimator


@dataclass(frozen=True)
class EnsembleResult:
    """Fused depth map, with the aligned output of each model."""

    depth: np.ndarray  # float32, shape (H, W), larger = nearer
    da_v2_depth: np.ndarray
    midas_depth: np.ndarray


def align_scale_shift(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Align source to target via least-squares scale and shift.

    Finds s, t minimizing ||s*source + t - target||^2 over valid pixels.
    """
    s_flat = source.ravel().astype(np.float64)
    t_flat = target.ravel().astype(np.float64)
    valid = np.isfinite(s_flat) & np.isfinite(t_flat)
    if valid.sum() < 100:
        return source
    A = np.stack([s_flat[valid], np.ones(valid.sum())], axis=1)
    sol, *_ = np.linalg.lstsq(A, t_flat[valid], rcond=None)
    s, t = float(sol[0]), float(sol[1])
    if not (np.isfinite(s) and np.isfinite(t)) or s <= 0:
        return source
    return (s * source.astype(np.float64) + t).astype(np.float32)


class EnsembleEstimator:
    """Depth Anything V2 + MiDaS via ONNX Runtime (CPU)."""

    def __init__(
        self, da_v2_path: str | Path | None = None, midas_path: str | Path | None = None
    ) -> None:
        self.da_v2 = DepthEstimator(da_v2_path)
        self.midas = MiDaSEstimator(midas_path)

    def predict(self, rgb: np.ndarray, tta: bool = False) -> EnsembleResult:
        """RGB uint8 (H, W, 3) -> fused disparity."""
        reference = self.da_v2.predict(rgb, tta=tta).depth
        aligned = align_scale_shift(self.midas.predict(rgb).depth, reference)
        return EnsembleResult(
            depth=((reference + aligned) / 2).astype(np.float32),
            da_v2_depth=reference,
            midas_depth=aligned,
        )
