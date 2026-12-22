"""MoGe-2 metric depth (Microsoft; code MIT, weights CC-BY-NC-SA-4.0).

The ONNX graph is the raw forward pass: an affine point map, a validity mask
and a metric scale. Turning that into meters needs the post-processing of the
official ``infer`` method, reimplemented here with numpy and scipy:

1. recover the Z shift, and the focal length when the camera did not provide
   it, by least squares on a 64x64 downsample;
2. depth = (z + shift) * metric_scale, in meters.

Passing the real focal length (EXIF) matters: on NYU Depth V2 it lowers the
mean distance error (see docs/evaluation.md).

:func:`predict_isolated` runs the model in a child process, so its memory is
returned to the system before the depth network loads.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.optimize import least_squares

from .paths import require_model

#: Token budgets (internal resolution). More tokens: finer, slower, heavier.
POWER_TOKENS = {"fast": 1200, "balanced": 1800, "precise": 3600}
DEFAULT_POWER = "balanced"

#: Downsample size for the focal/shift solve (from the official code).
_SOLVE_SIZE = 64


@dataclass(frozen=True)
class MoGeResult:
    """Metric depth from MoGe-2.

    ``depth`` is float32 (H, W) in meters; invalid pixels (masked out or
    non-positive after the shift) are ``np.inf``. ``fov_x_deg`` is the
    recovered horizontal field of view in degrees.
    """

    depth: np.ndarray
    fov_x_deg: float


def _normalized_view_plane_uv(width: int, height: int) -> np.ndarray:
    """View-plane UV grid, optical center at the image center.

    Port of ``normalized_view_plane_uv`` from the official MoGe geometry
    code (MIT). UV spans are normalized by the image diagonal.
    """
    aspect = width / height
    span_x = aspect / (1 + aspect**2) ** 0.5
    span_y = 1 / (1 + aspect**2) ** 0.5
    u = np.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width)
    v = np.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height)
    uu, vv = np.meshgrid(u, v, indexing="xy")
    return np.stack([uu, vv], axis=-1)


def _nearest_resize(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = arr.shape[:2]
    yi = np.minimum((np.arange(out_h) * h / out_h).astype(int), h - 1)
    xi = np.minimum((np.arange(out_w) * w / out_w).astype(int), w - 1)
    return arr[yi][:, xi]


def _solve_shift(uv: np.ndarray, xyz: np.ndarray, focal: float | None) -> tuple[float, float]:
    """Solve ``min |focal * xy / (z + shift) - uv|`` for the shift, and the focal if unknown.

    For a given shift the optimal focal is closed-form, so the problem is
    one-dimensional in both cases.
    """
    xy, z = xyz[:, :2], xyz[:, 2]

    def project(shift: float) -> tuple[np.ndarray, float]:
        projected = xy / (z + shift)[:, None]
        f = focal if focal is not None else (projected * uv).sum() / np.square(projected).sum()
        return projected, float(f)

    def residuals(shift: np.ndarray) -> np.ndarray:
        projected, f = project(shift)
        return (f * projected - uv).ravel()

    shift = float(least_squares(residuals, x0=0.0, ftol=1e-3, method="lm").x[0])
    return shift, project(shift)[1]


def _recover_focal_shift(
    points: np.ndarray, mask: np.ndarray, focal: float | None = None
) -> tuple[float, float]:
    """Recover (shift, focal) from a point map on the official downsampled grid."""
    height, width = mask.shape
    keep = _nearest_resize(mask, _SOLVE_SIZE, _SOLVE_SIZE)
    if keep.sum() < 2:
        raise ValueError("no measurable surface in this image")
    uv = _nearest_resize(_normalized_view_plane_uv(width, height), _SOLVE_SIZE, _SOLVE_SIZE)
    xyz = _nearest_resize(points, _SOLVE_SIZE, _SOLVE_SIZE)
    return _solve_shift(uv[keep], xyz[keep], focal)


class MoGeEstimator:
    """MoGe-2 ViT-S via ONNX Runtime (CPU), metric depth output."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        path = require_model(model_path, "moge2_vits_normal.onnx", "distance")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def predict(
        self,
        rgb: np.ndarray,
        num_tokens: int = POWER_TOKENS[DEFAULT_POWER],
        focal_px: float | None = None,
    ) -> MoGeResult:
        """RGB uint8 (H, W, 3) -> metric depth and horizontal field of view.

        ``focal_px`` is the focal length in pixels of ``rgb`` when the camera
        provides it; otherwise the focal is estimated from the image.
        """
        height, width = rgb.shape[:2]
        half_diagonal = float(np.hypot(width, height)) / 2.0
        # The official inference feeds [0, 1]; normalization is in the graph.
        inp = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        points, _normal, mask, scale = self.session.run(
            None, {"image": inp, "num_tokens": np.array(num_tokens, dtype=np.int64)}
        )
        points = points[0].astype(np.float64)
        valid = mask[0] > 0.5
        known = focal_px / half_diagonal if focal_px else None
        shift, focal = _recover_focal_shift(points, valid, known)
        depth = (points[..., 2] + shift) * float(np.asarray(scale).reshape(-1)[0])
        depth = np.where(valid & (depth > 0), depth, np.inf).astype(np.float32)
        fov = float(np.degrees(2 * np.arctan(width / 2.0 / (focal * half_diagonal))))
        return MoGeResult(depth=depth, fov_x_deg=fov)


def predict_isolated(rgb: np.ndarray, num_tokens: int, focal_px: float | None = None) -> MoGeResult:
    """Same as :meth:`MoGeEstimator.predict`, in a child process."""
    require_model(None, "moge2_vits_normal.onnx", "distance")
    with tempfile.TemporaryDirectory(prefix="deeprelief-") as tmp:
        source, target = Path(tmp) / "in.npy", Path(tmp) / "out.npz"
        np.save(source, rgb)
        command = [sys.executable, "-m", "deeprelief.moge", str(source), str(target)]
        done = subprocess.run(
            [*command, str(num_tokens), str(focal_px or 0.0)],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
        )
        if done.returncode != 0:
            reason = (done.stderr.strip().splitlines() or ["unknown error"])[-1]
            raise RuntimeError(f"distance estimation failed: {reason}")
        with np.load(target) as data:
            return MoGeResult(depth=data["depth"], fov_x_deg=float(data["fov"]))


def _main(argv: list[str]) -> None:
    source, target, tokens, focal = argv
    result = MoGeEstimator().predict(np.load(source), int(tokens), float(focal) or None)
    np.savez(target, depth=result.depth, fov=result.fov_x_deg)


if __name__ == "__main__":
    _main(sys.argv[1:])
