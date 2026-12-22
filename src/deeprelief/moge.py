"""MoGe-2 depth estimator (Microsoft, MIT license).

MoGe-2 (vits-normal) outputs an affine point map, a foreground mask and
a metric scale factor. Turning that into depth requires the model's own
post-processing (see ``MoGeModel.infer`` in the official repository):

1. recover the focal length and the Z shift from the point map by
   least squares on a 64x64 downsample (``solve_optimal_focal_shift``,
   reimplemented here with scipy from the official geometry code,
   which is MIT-licensed like the model);
2. depth = (point_z + shift) * metric_scale, in meters.

The previous version of this module skipped step 1 and returned the raw
Z channel, which is meaningless on its own; that is why MoGe-2 was
disabled in 2026-10. This implementation reproduces the official
pipeline on top of the ONNX forward pass.
"""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.optimize import least_squares

#: Default number of tokens (controls internal resolution). The official
#: ``infer`` maps resolution_level 9 (its default) to the top of the
#: model's token range, 3600 for the ViT-S variant.
DEFAULT_NUM_TOKENS = 3600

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

    @property
    def disparity(self) -> np.ndarray:
        """Inverse depth (larger = nearer), DeepRelief convention."""
        return np.where(np.isfinite(self.depth), 1.0 / np.maximum(self.depth, 0.1), 0.0).astype(
            np.float32
        )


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


def _solve_optimal_focal_shift(uv: np.ndarray, xyz: np.ndarray) -> tuple[float, float]:
    """Solve ``min |focal * xy / (z + shift) - uv|`` for shift and focal.

    Port of the official solver (MIT): for a given shift the optimal
    focal is closed-form, so the least-squares problem is 1-D in shift.
    """
    uv_r = uv.reshape(-1, 2)
    xy = xyz[..., :2].reshape(-1, 2)
    z = xyz[..., 2].reshape(-1)

    def residuals(uv_: np.ndarray, xy_: np.ndarray, z_: np.ndarray, shift: np.ndarray) -> np.ndarray:
        xy_proj = xy_ / (z_ + shift)[:, None]
        f = (xy_proj * uv_).sum() / np.square(xy_proj).sum()
        return (f * xy_proj - uv_).ravel()

    solution = least_squares(partial(residuals, uv_r, xy, z), x0=0.0, ftol=1e-3, method="lm")
    shift = float(solution["x"].squeeze())
    xy_proj = xy / (z + shift)[:, None]
    focal = float((xy_proj * uv_r).sum() / np.square(xy_proj).sum())
    return shift, focal


def _recover_focal_shift(points: np.ndarray, mask_binary: np.ndarray) -> tuple[float, float]:
    """Recover (shift, focal) from a point map, official downsampled solve."""
    height, width = mask_binary.shape
    uv = _normalized_view_plane_uv(width, height)
    points_lr = _nearest_resize(points, _SOLVE_SIZE, _SOLVE_SIZE)
    uv_lr = _nearest_resize(uv, _SOLVE_SIZE, _SOLVE_SIZE)
    mask_lr = _nearest_resize(mask_binary.astype(np.float32), _SOLVE_SIZE, _SOLVE_SIZE) > 0
    if mask_lr.sum() < 2:
        return 0.0, 1.0
    return _solve_optimal_focal_shift(uv_lr[mask_lr], points_lr[mask_lr])


class MoGeEstimator:
    """MoGe-2 vits-normal via ONNX Runtime (CPU), metric depth output."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        if model_path:
            path = Path(model_path)
        else:
            path = Path(__file__).parent.parent.parent / "models" / "moge2_onnx" / "model.onnx"
        if not path.exists():
            raise FileNotFoundError(f"MoGe-2 ONNX model not found: {path}")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def predict(self, rgb: np.ndarray, num_tokens: int = DEFAULT_NUM_TOKENS) -> MoGeResult:
        """RGB uint8 (H, W, 3) -> metric depth (meters) + recovered FOV."""
        height, width = rgb.shape[:2]
        # The official inference feeds the image in [0, 1]; normalization
        # happens inside the exported forward pass.
        inp = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        points, _normal, mask, scale = self.session.run(
            None, {"image": inp, "num_tokens": np.array(num_tokens, dtype=np.int64)}
        )
        points = points[0].astype(np.float64)
        mask_binary = mask[0] > 0.5
        metric_scale = float(np.asarray(scale).reshape(-1)[0])

        shift, focal = _recover_focal_shift(points, mask_binary)
        depth = (points[..., 2] + shift) * metric_scale
        valid = mask_binary & (depth > 0)
        depth = np.where(valid, depth, np.inf).astype(np.float32)

        diagonal = float(np.hypot(width, height))
        fov_x_deg = float(np.degrees(2 * np.arctan((width / diagonal) / focal)))
        return MoGeResult(depth=depth, fov_x_deg=fov_x_deg)
