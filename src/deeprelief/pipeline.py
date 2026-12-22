"""One image in, a :class:`Scene` out, shared by the command line and the server.

The networks run once, in :func:`analyze`. Everything else (maps, effects, 3D,
measurements) derives from the resulting scene, so the outputs always agree.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from deeprelief import effects, geometry
from deeprelief.camera import CameraIntrinsics, default_intrinsics, intrinsics_from_exif
from deeprelief.depth import DepthEstimator
from deeprelief.export import render_preview, save_glb, save_ply
from deeprelief.metric import FIT_RANGE_M, anchor_disparity
from deeprelief.moge import DEFAULT_POWER, POWER_TOKENS, predict_isolated
from deeprelief.paths import require_model

#: Working resolution cap (long edge, pixels): bounds memory, time and mesh size.
WORKING_LONG_EDGE = 768

#: Without a metric map, pixels below this fraction of the maximum disparity are
#: treated as sky and left out of the 3D view.
INFINITY_DISPARITY_RATIO = 0.01

DEPTH_MODELS = ("small", "base", "large")


@dataclass(frozen=True)
class Options:
    """How to analyze an image."""

    model: str = "small"
    quality: bool = False
    ensemble: bool = False
    tta: bool = False
    distance: bool = False
    power: str = DEFAULT_POWER

    def __post_init__(self) -> None:
        if self.model not in DEPTH_MODELS:
            raise ValueError(f"unknown depth model: {self.model}")
        if self.power not in POWER_TOKENS:
            raise ValueError(f"unknown power: {self.power}")


@dataclass(frozen=True)
class Scene:
    """Everything known about one image, at working resolution."""

    rgb: np.ndarray
    disparity: np.ndarray  # relative, larger = nearer
    intrinsics: CameraIntrinsics
    depth_m: np.ndarray | None  # meters, inf where nothing can be measured
    source_size: tuple[int, int]  # (width, height) of the upright source image
    seconds: float


@dataclass(frozen=True)
class Geometry:
    """Point cloud in the camera frame, plus the pixels it comes from."""

    points: np.ndarray
    colors: np.ndarray
    valid: np.ndarray


def load_rgb(image_path: str | Path) -> np.ndarray:
    """Read an image upright: phones store the rotation in EXIF."""
    with Image.open(image_path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))


def fit_working_size(
    rgb: np.ndarray, intrinsics: CameraIntrinsics
) -> tuple[np.ndarray, CameraIntrinsics]:
    """Downsample image and intrinsics to the working cap, keeping pixels square."""
    h, w = rgb.shape[:2]
    scale = min(1.0, WORKING_LONG_EDGE / max(w, h))
    if scale >= 1.0:
        return rgb, intrinsics
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = np.asarray(Image.fromarray(rgb).resize(size, Image.LANCZOS))
    return small, replace(
        intrinsics,
        fx=intrinsics.fx * scale,
        fy=intrinsics.fy * scale,
        cx=intrinsics.cx * scale,
        cy=intrinsics.cy * scale,
    )


@lru_cache(maxsize=1)
def _depth_estimator(path: Path) -> DepthEstimator:
    return DepthEstimator(path)


def relative_disparity(rgb: np.ndarray, options: Options) -> np.ndarray:
    """Run the relative depth networks: larger = nearer, no unit."""
    path = require_model(None, f"depth_anything_v2_{options.model}.onnx", options.model)
    tta = options.tta
    if options.ensemble:
        from deeprelief.ensemble import EnsembleEstimator

        disparity = EnsembleEstimator(da_v2_path=path).predict(rgb, tta=tta).depth
    else:
        disparity = _depth_estimator(path).predict(rgb, tta=tta).depth
    if options.quality:
        from deeprelief.refine import quality_refine

        disparity = quality_refine(rgb, disparity)
    return disparity


def analyze(image_path: str | Path, options: Options | None = None) -> Scene:
    """Run the selected networks on one image."""
    options = options or Options()
    started = time.perf_counter()
    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"image not found: {source}")
    full = load_rgb(source)
    height, width = full.shape[:2]
    camera = intrinsics_from_exif(source)
    rgb, intrinsics = fit_working_size(full, camera or default_intrinsics(width, height))

    metric = None
    if options.distance:
        # First, in its own process: the two networks never share memory.
        metric = predict_isolated(
            rgb, POWER_TOKENS[options.power], intrinsics.fx if camera else None
        )
        if camera is None:
            h, w = rgb.shape[:2]
            intrinsics = replace(
                default_intrinsics(w, h, metric.fov_x_deg),
                source=f"estimated-fov-{metric.fov_x_deg:.0f}",
            )
    disparity = relative_disparity(rgb, options)
    depth_m = anchor_disparity(disparity, metric.depth) if metric else None
    return Scene(
        rgb=rgb,
        disparity=disparity,
        intrinsics=intrinsics,
        depth_m=depth_m,
        source_size=(width, height),
        seconds=time.perf_counter() - started,
    )


def build_geometry(scene: Scene) -> Geometry:
    """Back-project a scene. True proportions when the scene is in meters."""
    if scene.depth_m is not None:
        depth = scene.depth_m
        valid = np.isfinite(depth) & (depth <= FIT_RANGE_M[1])
    else:
        depth = geometry.disparity_to_relief_depth(scene.disparity)
        valid = scene.disparity > INFINITY_DISPARITY_RATIO * float(scene.disparity.max())
    valid = valid & ~geometry.occlusion_mask(depth)
    points, colors = geometry.depth_to_pointcloud(depth, scene.intrinsics, scene.rgb, valid)
    return Geometry(points, colors, valid)


def save_depth_map(scene: Scene, path: Path) -> Path:
    Image.fromarray(effects.depth_preview_gray(scene.disparity)).save(path)
    return path


def save_color_map(scene: Scene, path: Path) -> Path:
    """Color heat map of depth; graduated in meters when the scene has them."""
    if scene.depth_m is not None:
        image = effects.colorize_meters(scene.depth_m)
    else:
        image = effects.colorize_depth(scene.disparity)
    Image.fromarray(image).save(path)
    return path


def save_3d_files(scene: Scene, shape: Geometry, stem: Path) -> tuple[Path, Path]:
    """Write ``.ply`` and ``.glb`` in meters. Requires a scene with distances."""
    if scene.depth_m is None:
        raise ValueError("3D files need distances: a relative map has no true proportions")
    height, width = shape.valid.shape
    points = geometry.to_y_up(shape.points)
    mesh = geometry.pointcloud_to_mesh(points, shape.colors, width, height, shape.valid)
    return (
        save_ply(points, shape.colors, stem.with_name(stem.name + ".ply")),
        save_glb(mesh, stem.with_name(stem.name + ".glb")),
    )


def save_3d_preview(shape: Geometry, path: Path) -> Path:
    Image.fromarray(render_preview(shape.points, shape.colors)).save(path)
    return path


#: Photo effects by name: file suffix.
EFFECTS = {
    "portrait": "_portrait.png",
    "fog": "_fog.png",
    "tilt-shift": "_tiltshift.png",
    "parallax": "_3d.gif",
}


def save_effect(scene: Scene, name: str, stem: Path) -> Path:
    path = stem.with_name(stem.name + EFFECTS[name])
    if name == "parallax":
        effects.parallax_gif(scene.rgb, scene.disparity, str(path))
        return path
    if name == "tilt-shift":
        image = effects.tilt_shift(scene.rgb)
    else:
        render = {"portrait": effects.portrait_blur, "fog": effects.depth_fog}[name]
        image = render(scene.rgb, scene.disparity)
    Image.fromarray(image).save(path)
    return path
