"""Distances in meters: a detailed relative map anchored on a metric one.

Depth Anything V2 gives sharp but unitless disparity; MoGe-2 gives meters with
softer detail. :func:`anchor_disparity` ties them together with the standard
relation ``1 / Z = a * disparity + b``, fitted robustly in relative error so
that near and far surfaces count equally and outliers do not drive the scale.

Every value is an estimate, never a tape measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import CameraIntrinsics

#: Metric samples used for the fit, in meters. Beyond, the estimate is too weak.
FIT_RANGE_M = (0.2, 80.0)
_FIT_MAX_SAMPLES = 200_000


@dataclass(frozen=True)
class Measurement:
    """Straight-line distances between two image points, and from the camera to each."""

    distance_m: float
    camera_to_a_m: float
    camera_to_b_m: float


def _consensus_line(x: np.ndarray, target: np.ndarray, trials: int = 300) -> np.ndarray:
    """Starting point of the fit: the line that most samples agree with.

    Least squares alone would start from a line already bent by the outliers,
    since surfaces wrongly placed far away also weigh the most.
    """
    rng = np.random.default_rng(0)
    pick = rng.choice(x.size, min(x.size, 2000), replace=False)
    xs, ys = x[pick], 1.0 / target[pick]
    i, j = rng.integers(0, xs.size, (2, trials))
    distinct = np.abs(xs[i] - xs[j]) > 1e-3 * np.ptp(xs)
    if not distinct.any():
        raise ValueError("the image has no usable depth variation")
    i, j = i[distinct], j[distinct]
    slope = (ys[i] - ys[j]) / (xs[i] - xs[j])
    offset = ys[i] - slope * xs[i]
    error = np.median(np.abs((slope[:, None] * xs + offset[:, None]) / ys - 1.0), axis=1)
    best = int(np.argmin(error))
    return np.array([slope[best], offset[best]])


def anchor_disparity(disparity: np.ndarray, metric_depth: np.ndarray) -> np.ndarray:
    """Relative disparity + metric depth map -> detailed depth in meters.

    Pixels without a metric estimate (sky, mirrors) are ``inf``.
    """
    d = np.asarray(disparity, dtype=np.float64)
    z = np.asarray(metric_depth, dtype=np.float64)
    if d.shape != z.shape:
        raise ValueError(f"shape mismatch: disparity {d.shape}, metric depth {z.shape}")
    measurable = np.isfinite(z) & (z > 0) & np.isfinite(d)
    usable = measurable & (z >= FIT_RANGE_M[0]) & (z <= FIT_RANGE_M[1])
    if usable.sum() < 100:
        raise ValueError("no measurable surface in this image")
    x, target = d[usable], z[usable]
    step = max(1, x.size // _FIT_MAX_SAMPLES)
    x, target = x[::step], target[::step]

    design = np.stack([x, np.ones_like(x)], axis=1)
    coef = _consensus_line(x, target)
    for _ in range(6):  # iteratively reweighted least squares, Huber loss
        residual = np.abs((design @ coef - 1.0 / target) * target)  # relative error
        scale = 1.4826 * float(np.median(residual)) + 1e-6
        weight = target * np.sqrt(np.minimum(1.0, 1.345 * scale / np.maximum(residual, 1e-9)))
        coef, *_ = np.linalg.lstsq(design * weight[:, None], weight / target, rcond=None)
    if coef[0] <= 0:
        raise ValueError("the depth and distance estimates disagree on this image")

    # The far end is bounded by what the metric model itself reported.
    floor = 1.0 / (1.5 * float(target.max()))
    depth = 1.0 / np.maximum(coef[0] * d + coef[1], floor)
    return np.where(measurable, depth, np.inf).astype(np.float32)


def depth_at(depth_m: np.ndarray, u: float, v: float, radius: int = 2) -> float:
    """Median depth around a point given in normalized coordinates (0..1)."""
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        raise ValueError("point outside the image")
    h, w = depth_m.shape
    x, y = min(int(u * w), w - 1), min(int(v * h), h - 1)
    patch = depth_m[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
    finite = patch[np.isfinite(patch)]
    if finite.size * 2 < patch.size:
        raise ValueError("no measurable surface at this point")
    return float(np.median(finite))


def measure(
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    a: tuple[float, float],
    b: tuple[float, float],
) -> Measurement:
    """Distances in meters for two normalized image points (0..1)."""
    h, w = depth_m.shape

    def unproject(point: tuple[float, float]) -> np.ndarray:
        z = depth_at(depth_m, *point)
        x = (point[0] * w - intrinsics.cx) / intrinsics.fx
        y = (point[1] * h - intrinsics.cy) / intrinsics.fy
        return np.array([x * z, y * z, z])

    pa, pb = unproject(a), unproject(b)
    return Measurement(*(float(np.linalg.norm(v)) for v in (pa - pb, pa, pb)))
