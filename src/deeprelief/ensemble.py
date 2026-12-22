"""Model ensemble for DeepRelief.

Combines Depth Anything V2 Small (DINOv2 backbone), MiDaS dpt-swinv2-tiny-256
(SwinV2 backbone), and MoGe-2 vits-normal (DINOv2 + point-map head). The
different architectures give decorrelated errors; per-pixel median fusion is
robust to outliers from any single model.

DA-V2 and MiDaS output disparity-like values (larger = nearer). MoGe-2 outputs
a point map whose Z channel is depth (larger = farther); it is inverted to
disparity-like before fusion. Each model is scale-shift aligned to DA-V2 via
least squares before fusion.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .depth import DepthEstimator, DepthResult
from .midas import MiDaSEstimator
from .moge import MoGeEstimator


@dataclass(frozen=True)
class EnsembleResult:
    """Fused depth map from the ensemble."""

    depth: np.ndarray  # float32, shape (H, W), larger = nearer
    da_v2_depth: np.ndarray  # individual model outputs (for debugging)
    midas_depth: np.ndarray
    moge_depth: np.ndarray | None = None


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
    """DA-V2 Small + MiDaS + MoGe-2 ensemble via ONNX Runtime (CPU)."""

    def __init__(
        self,
        da_v2_path: str | Path | None = None,
        midas_path: str | Path | None = None,
        moge_path: str | Path | None = None,
        use_moge: bool = False,
    ) -> None:
        # MoGe-2 is OFF by default: the official ONNX export outputs raw affine
        # points that need the full focal-recovery post-processing (not yet
        # implemented). Enabling it currently degrades the fusion. See CONTEXT.md.
        self.da_v2 = DepthEstimator(da_v2_path)
        self.midas = MiDaSEstimator(midas_path)
        self.use_moge = use_moge
        self.moge = MoGeEstimator(moge_path) if use_moge else None

    def predict(self, rgb: np.ndarray, tta: bool = False) -> EnsembleResult:
        """RGB uint8 (H, W, 3) -> fused depth map.

        Runs all models, aligns each to DA-V2, fuses via per-pixel median.
        If tta=True, DA-V2 uses test-time augmentation (flip).
        """
        # DA-V2 (with optional TTA)
        da_result: DepthResult = self.da_v2.predict(rgb, tta=tta)
        da_depth = da_result.depth

        # MiDaS (no TTA, it's already fast)
        midas_depth = self.midas.predict(rgb).depth

        # Align MiDaS to DA-V2 scale
        midas_aligned = align_scale_shift(midas_depth, da_depth)

        depths = [da_depth.astype(np.float64), midas_aligned.astype(np.float64)]
        moge_aligned = None

        if self.use_moge and self.moge is not None:
            # MoGe-2 outputs depth (larger = farther); invert to disparity-like
            moge_result = self.moge.predict(rgb)
            # Resize MoGe output to match DA-V2 (MoGe runs at native res)
            from PIL import Image as PILImage

            moge_d = moge_result.depth
            if moge_d.shape != da_depth.shape:
                moge_img = PILImage.fromarray(moge_d, mode="F")
                moge_d = np.asarray(
                    moge_img.resize((da_depth.shape[1], da_depth.shape[0]), PILImage.BILINEAR),
                    dtype=np.float32,
                )
            # Invert: disparity-like = -depth (then align handles scale)
            moge_disp = -moge_d.astype(np.float64)
            moge_aligned = align_scale_shift(moge_disp.astype(np.float32), da_depth)
            depths.append(moge_aligned.astype(np.float64))

        # Per-pixel median fusion (robust to outliers)
        stacked = np.stack(depths, axis=0)
        fused = np.median(stacked, axis=0).astype(np.float32)

        return EnsembleResult(
            depth=fused,
            da_v2_depth=da_depth,
            midas_depth=midas_aligned,
            moge_depth=moge_aligned,
        )
