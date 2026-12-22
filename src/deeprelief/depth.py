"""Monocular depth inference with ONNX Runtime.

Loads the verified Depth Anything V2 Small ONNX export and maps a photo to a
relative depth map. Preprocessing mirrors the official Depth-Anything-V2
inference script (resize to 518, ImageNet normalization) so that published
numbers stay comparable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_FILENAME = "depth_anything_v2_small.onnx"

#: Official inference resolution of Depth Anything V2. Lower it if CPU is too
#: slow; any change must be re-measured (see tools/eval.py).
#: Model input size (square). Depth Anything V2 Small runs at 518.
INPUT_SIZE = 518

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class DepthResult:
    """Raw model output.

    Depth Anything V2 Small outputs disparity-like values: **larger = nearer**,
    verified empirically on 2026-10-19 (near vs far regions on 3 photos; sky and
    infinity fall to ~0). Use :func:`deeprelief.geometry.disparity_to_depth` to
    get depth-like values (larger = farther) for 3D reconstruction. Evaluation
    (delta1/AbsRel) scores this raw output directly after scale/shift alignment.
    """

    depth: np.ndarray  # (H, W) float32, at the *original* image resolution
    inference_size: tuple[int, int]


def preprocess(rgb: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """uint8 RGB (H, W, 3) -> float32 NCHW tensor ready for the model.

    The image is resized to a square (the exported ONNX model has a fixed
    518x518 input; see tools/export_onnx.py for why dynamic shapes were
    dropped). A 60-image check showed square-stretch vs aspect-preserving
    resize scores identically (delta1 0.898 vs 0.896), so the stretch costs
    nothing measurable on the benchmark.
    """
    from PIL import Image

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) RGB, got shape {rgb.shape}")
    small = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))[np.newaxis].astype(np.float32)


class DepthEstimator:
    """Thin wrapper around an ONNX Runtime session. CPU-only by design."""

    def __init__(self, model_path: str | Path) -> None:
        import onnxruntime as ort

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found: {path}\n"
                "Run MacConfig.py (macOS) or WindowsConfig.py (Windows) first."
            )
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def predict(self, rgb: np.ndarray, tta: bool = False) -> DepthResult:
        """RGB uint8 image of shape (H, W, 3) -> relative depth map.

        The model runs at fixed 518x518 (see :func:`preprocess`); its output
        is upsampled back to (H, W) with joint bilateral upsampling guided by
        the input RGB, so depth edges align with image edges instead of
        blurring across them. For images larger than 518px, tiled inference
        is used automatically (see :meth:`predict_tiled`).

        If ``tta`` is True, test-time augmentation is applied: predictions
        from the original and horizontally-flipped image are averaged, which
        reduces noise and left/right bias.
        """
        h, w = rgb.shape[:2]
        if tta:
            return self._predict_tta(rgb)
        if h > INPUT_SIZE or w > INPUT_SIZE:
            return self.predict_tiled(rgb)
        return self._predict_single(rgb)

    def _predict_tta(self, rgb: np.ndarray) -> DepthResult:
        """Test-time augmentation: average original + horizontal flip."""
        base = self.predict(rgb, tta=False)
        flipped = self.predict(np.fliplr(rgb), tta=False)
        # Unflip the flipped prediction and average
        unflipped = np.fliplr(flipped.depth)
        # Scale-shift align the flipped prediction to the base
        a = unflipped.ravel()
        b = base.depth.ravel()
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.sum() > 100:
            A = np.stack([a[valid], np.ones(valid.sum())], axis=1)
            sol, *_ = np.linalg.lstsq(A, b[valid], rcond=None)
            s, t = float(sol[0]), float(sol[1])
            if np.isfinite(s) and np.isfinite(t) and s > 0:
                unflipped = s * unflipped + t
        averaged = (base.depth.astype(np.float64) + unflipped.astype(np.float64)) / 2
        return DepthResult(
            depth=averaged.astype(np.float32),
            inference_size=base.inference_size,
        )

    def _predict_single(self, rgb: np.ndarray) -> DepthResult:
        """Run the model once; upsample with joint bilateral if needed."""
        from deeprelief.geometry import joint_bilateral_upsample

        h, w = rgb.shape[:2]
        tensor = preprocess(rgb, size=INPUT_SIZE)
        _, _, in_h, in_w = tensor.shape
        out = self._session.run(None, {self._input_name: tensor})[0]
        depth = np.asarray(out, dtype=np.float32)
        while depth.ndim > 2:
            depth = depth[0]
        if (h, w) == depth.shape:
            upsampled = depth
        else:
            upsampled = joint_bilateral_upsample(depth, rgb)
        return DepthResult(
            depth=np.asarray(upsampled, dtype=np.float32),
            inference_size=(in_h, in_w),
        )

    def predict_tiled(
        self, rgb: np.ndarray, tile_size: int = INPUT_SIZE, overlap: int = 128
    ) -> DepthResult:
        """Tiled inference for images larger than the model's native resolution.

        The image is split into overlapping tiles; each tile is processed
        independently. Since the model outputs relative depth, tiles are
        scale-shift aligned to their neighbors via least squares on the
        overlap region before Gaussian-weighted blending. This recovers fine
        details that a single 518px inference would miss.
        """

        h, w = rgb.shape[:2]
        if h <= tile_size and w <= tile_size:
            return self._predict_single(rgb)

        # Tile positions with overlap. An axis smaller than the tile gets a
        # single position at 0 (the tile is padded by the loop below).
        stride = tile_size - overlap

        def _positions(length: int) -> list[int]:
            if length <= tile_size:
                return [0]
            pos = list(range(0, length - tile_size + 1, stride))
            if pos[-1] + tile_size < length:
                pos.append(length - tile_size)
            return pos

        ys = _positions(h)
        xs = _positions(w)

        # Accumulators for weighted blending
        depth_sum = np.zeros((h, w), dtype=np.float64)
        weight_sum = np.zeros((h, w), dtype=np.float64)
        # Canvas of already-placed (aligned) depth for scale-shift reference
        canvas = np.zeros((h, w), dtype=np.float64)
        canvas_weight = np.zeros((h, w), dtype=np.float64)

        # Gaussian weight mask (1 at center, ~0 at edges)
        yy, xx = np.mgrid[0:tile_size, 0:tile_size].astype(np.float32)
        cy, cx = tile_size / 2, tile_size / 2
        sigma = tile_size / 4
        tile_weight = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / sigma**2)

        for y0 in ys:
            for x0 in xs:
                tile_rgb = rgb[y0 : y0 + tile_size, x0 : x0 + tile_size]
                th, tw = tile_rgb.shape[:2]
                if th < tile_size or tw < tile_size:
                    padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                    padded[:th, :tw] = tile_rgb
                    tile_rgb = padded
                result = self._predict_single(tile_rgb)
                tile_depth = result.depth[:th, :tw].astype(np.float64)
                tw_ = tile_weight[:th, :tw]

                # Scale-shift align to canvas using overlap region
                ov = (canvas_weight[y0 : y0 + th, x0 : x0 + tw] > 1e-9) & np.isfinite(tile_depth)
                if ov.sum() > 100:
                    a = tile_depth[ov].ravel()
                    b = canvas[y0 : y0 + th, x0 : x0 + tw][ov].ravel()
                    # Least squares: b ≈ s*a + t
                    A = np.stack([a, np.ones_like(a)], axis=1)
                    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
                    s, t = float(sol[0]), float(sol[1])
                    if np.isfinite(s) and np.isfinite(t) and s > 0:
                        tile_depth = s * tile_depth + t

                depth_sum[y0 : y0 + th, x0 : x0 + tw] += tile_depth * tw_
                weight_sum[y0 : y0 + th, x0 : x0 + tw] += tw_
                # Update canvas with the aligned tile (for next alignments)
                canvas[y0 : y0 + th, x0 : x0 + tw] = np.where(
                    tw_ > canvas_weight[y0 : y0 + th, x0 : x0 + tw],
                    tile_depth,
                    canvas[y0 : y0 + th, x0 : x0 + tw],
                )
                canvas_weight[y0 : y0 + th, x0 : x0 + tw] = np.maximum(
                    canvas_weight[y0 : y0 + th, x0 : x0 + tw], tw_
                )

        blended = (depth_sum / np.maximum(weight_sum, 1e-12)).astype(np.float32)
        return DepthResult(depth=blended, inference_size=(tile_size, tile_size))


def default_model_path() -> Path:
    """Best-effort location of the verified ONNX model.

    Never derived from ``__file__``: with a regular (non-editable) install the
    package lives in site-packages while the weights live next to the project.
    Resolution order: ``DEEPRELIEF_MODELS`` env dir, else ``./models`` under the
    current working directory. ``main.py`` always passes an explicit path, so
    this is only a fallback for direct library use.
    """
    env = os.environ.get("DEEPRELIEF_MODELS")
    base = Path(env) if env else Path.cwd()
    return (base / "models" / MODEL_FILENAME).resolve()
