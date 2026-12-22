"""Depth refinement for DeepRelief.

Post-processing stages that sharpen the fused depth map before it is
rendered or projected, without any additional model:

- :func:`guided_filter`: the edge-preserving filter of He, Sun & Tang
  (ECCV 2010): the RGB image guides a local linear model of the depth, so
  flat areas are smoothed while depth edges snap onto image edges.
- :func:`refine_depth`: pipeline-facing wrapper working on disparity maps.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def _box_filter(x: np.ndarray, radius: int) -> np.ndarray:
    return uniform_filter(x, size=2 * radius + 1, mode="nearest")


def guided_filter(
    guide_rgb: np.ndarray,
    src: np.ndarray,
    radius: int = 8,
    eps: float = 1e-3,
) -> np.ndarray:
    """Filter ``src`` guided by ``guide_rgb`` (He et al. 2010, color guide).

    Assumes a local linear model q = a*I + b per window; the coefficients
    are averaged over windows (box filters), which yields edge-preserving
    smoothing: where the guide has an edge, the output keeps it; where the
    guide is flat, the output is averaged. Inputs are float arrays; the
    guide is (H, W, 3) in [0, 1], src is (H, W). Returns float32 (H, W).
    """
    guide = guide_rgb.astype(np.float64)
    p = src.astype(np.float64)
    mean_i = np.stack([_box_filter(guide[..., c], radius) for c in range(3)], axis=-1)
    mean_p = _box_filter(p, radius)
    corr_ip = np.stack([_box_filter(guide[..., c] * p, radius) for c in range(3)], axis=-1)
    cov_ip = corr_ip - mean_i * mean_p[..., None]

    # Per-window 3x3 covariance of the guide.
    var = np.empty((*src.shape, 3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            corr = _box_filter(guide[..., a] * guide[..., b], radius)
            var[..., a, b] = corr - mean_i[..., a] * mean_i[..., b]
    var += eps * np.eye(3)

    # a = Sigma^-1 * cov_ip, solved per pixel.
    a_coef = np.linalg.solve(var, cov_ip[..., None])[..., 0]
    b_coef = mean_p - np.einsum("...c,...c->...", a_coef, mean_i)

    mean_a = np.stack([_box_filter(a_coef[..., c], radius) for c in range(3)], axis=-1)
    mean_b = _box_filter(b_coef, radius)
    out = np.einsum("...c,...c->...", mean_a, guide) + mean_b
    return out.astype(np.float32)


def consolidate_regions(
    disparity: np.ndarray,
    labels: np.ndarray,
    strength: float = 0.55,
    min_area: int = 400,
    max_correction: float = 0.08,
) -> np.ndarray:
    """Make depth coherent inside each object region.

    For every region (from deeprelief.masks), a plane is fitted to the
    disparity by least squares and the disparity is blended toward it.
    A plane preserves the legitimate depth gradient of a slanted surface
    (road, car side, wall) while removing intra-object noise and wobble;
    the correction is clipped so a bad fit can never drag a pixel far.
    Small regions and unassigned pixels (label 0) keep their original values.
    """
    out = disparity.astype(np.float64).copy()
    h, w = disparity.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # Normalize coordinates for a well-conditioned fit.
    xn, yn = xx / max(w - 1, 1), yy / max(h - 1, 1)
    limit = max_correction * _disp_range(disparity)
    for region in np.unique(labels):
        if region == 0:  # leftover pixels scattered over the image, not an object
            continue
        mask = labels == region
        area = int(mask.sum())
        if area < min_area:
            continue
        d = disparity[mask].astype(np.float64)
        a_mat = np.stack([xn[mask], yn[mask], np.ones(area)], axis=1)
        coef, *_ = np.linalg.lstsq(a_mat, d, rcond=None)
        plane = a_mat @ coef
        correction = np.clip(plane - d, -limit, limit)
        out[mask] = d + strength * correction
    return out.astype(np.float32)


def _disp_range(disparity: np.ndarray) -> float:
    return float(np.percentile(disparity, 98) - np.percentile(disparity, 2)) or 1.0


def quality_refine(rgb: np.ndarray, disparity: np.ndarray) -> np.ndarray:
    """The full quality-mode refinement chain for one disparity map.

    Stages (each a bricolage brick with its own job):
    1. MobileSAM object masks -> per-region plane consolidation, so every
       object carries coherent depth instead of model wobble.
    2. TEED learned edges -> barrier for the guided filter, so smoothing
       never bleeds across a probable object contour.

    Requires the quality models (models/mobilesam_*.onnx, models/teed.onnx);
    raises FileNotFoundError with the file name when they are missing.
    """
    from deeprelief.edges import EdgeDetector, edge_barrier
    from deeprelief.masks import MaskGenerator

    labels = MaskGenerator().predict(rgb).labels
    consolidated = consolidate_regions(disparity, labels)
    barrier = edge_barrier(EdgeDetector().predict(rgb))
    return refine_depth(rgb, consolidated, barrier=barrier)


def refine_depth(
    rgb: np.ndarray,
    disparity: np.ndarray,
    radius: int = 8,
    eps: float = 4e-3,
    strength: float = 0.5,
    barrier: np.ndarray | None = None,
) -> np.ndarray:
    """Edge-snap a disparity map onto the RGB image structure.

    ``strength`` blends between the input (0) and the fully guided output
    (1) so the stage can be dialed rather than binary. ``barrier`` is an
    optional [0, 1] map (see deeprelief.edges.edge_barrier): where the
    barrier is strong, the original disparity is restored after filtering,
    so a sharp depth step on a probable contour is never smoothed away.
    """
    guide = rgb.astype(np.float64) / 255.0
    filtered = guided_filter(guide, disparity.astype(np.float64), radius=radius, eps=eps)
    out = disparity * (1 - strength) + filtered * strength
    if barrier is not None:
        out = out * (1 - barrier) + disparity * barrier
    return out.astype(np.float32)
