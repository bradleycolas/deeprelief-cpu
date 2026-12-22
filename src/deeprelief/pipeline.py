"""One-call photo -> 3D pipeline, shared by the CLI and the web server.

Keeping the orchestration here (instead of duplicating it in main.py and
server.py) means the CLI output and the web UI can never silently diverge.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image

from deeprelief.camera import CameraIntrinsics, default_intrinsics, intrinsics_from_exif
from deeprelief.depth import DepthEstimator, default_model_path
from deeprelief.export import render_preview, save_glb, save_ply
from deeprelief.geometry import (
    depth_to_pointcloud,
    discontinuity_mask,
    disparity_to_visual_depth,
    pointcloud_to_mesh,
    smooth_depth,
)

#: Working resolution cap for meshing (long edge, pixels). The depth model runs
#: at 518 regardless; this cap only bounds the bilateral filter's memory
#: (25 windows x H x W float32) and the mesh size on multi-megapixel photos.
WORKING_LONG_EDGE = 768

#: Pixels whose disparity falls below this fraction of the frame's max disparity
#: are treated as "at infinity" (sky, far haze): they carry no usable 3D
#: information, and keeping them would send the mesh background to infinity and
#: shrink the subject to a speck. They are excluded from the cloud and the mesh.
#: The depth map itself (used for scoring) is never altered.
INFINITY_DISPARITY_RATIO = 0.01


class PhotoResult(TypedDict):
    ply: str
    glb: str
    preview: str
    points: int
    seconds: float


def load_rgb(image_path: Path) -> tuple[np.ndarray, int, int]:
    with Image.open(image_path) as img:
        rgb = np.asarray(img.convert("RGB"))
        w, h = img.size
    return rgb, w, h


def fit_working_size(
    rgb: np.ndarray, intrinsics: CameraIntrinsics
) -> tuple[np.ndarray, CameraIntrinsics]:
    """Downsample photo + intrinsics to the working cap, keeping pixels square."""
    h, w = rgb.shape[:2]
    scale = min(1.0, WORKING_LONG_EDGE / max(w, h))
    if scale >= 1.0:
        return rgb, intrinsics
    new_w, new_h = round(w * scale), round(h * scale)
    small = np.asarray(Image.fromarray(rgb).resize((new_w, new_h), Image.BILINEAR))
    scaled = CameraIntrinsics(
        fx=intrinsics.fx * scale,
        fy=intrinsics.fy * scale,
        cx=intrinsics.cx * scale,
        cy=intrinsics.cy * scale,
        source=intrinsics.source,
    )
    return small, scaled


def process_photo_arrays(
    image_path: str | Path,
    output_dir: str | Path | None = None,
    estimator: DepthEstimator | None = None,
    model_path: str | Path | None = None,
    tta: bool = False,
    ensemble: bool = False,
    quality: bool = False,
) -> tuple[PhotoResult, np.ndarray, np.ndarray]:
    """Full pipeline, returning (result, points, colors).

    Steps: load -> intrinsics (EXIF, else heuristic) -> depth (ONNX) ->
    smooth -> discontinuity cut -> point cloud -> mesh -> PLY + GLB + preview.
    The returned arrays let callers (e.g. the web server) reuse the geometry
    without running inference twice.

    If ``tta`` is True, test-time augmentation (horizontal flip averaging)
    is applied for higher depth quality at ~2x inference cost.

    If ``ensemble`` is True, the DA-V2 + MiDaS ensemble is used instead of
    DA-V2 alone. This gives more robust depth at ~1.3x inference cost
    (MiDaS tiny is fast).

    If ``quality`` is True, the full quality chain runs: ensemble + TTA,
    then MobileSAM region consolidation and TEED-barrier guided filtering
    of the disparity (see deeprelief.refine.quality_refine). Much slower
    (tens of seconds), visibly sharper object separation.
    """
    started = time.perf_counter()
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"photo not found: {src}")
    outdir = Path(output_dir) if output_dir is not None else src.parent
    outdir.mkdir(parents=True, exist_ok=True)

    rgb_full, w, h = load_rgb(src)
    intrinsics = intrinsics_from_exif(src) or default_intrinsics(w, h)
    rgb, intrinsics = fit_working_size(rgb_full, intrinsics)

    if ensemble or quality:
        from .ensemble import EnsembleEstimator

        ens = EnsembleEstimator(da_v2_path=model_path)
        disparity = ens.predict(rgb, tta=tta or quality).depth
    else:
        estimator = estimator or DepthEstimator(model_path or default_model_path())
        disparity = estimator.predict(rgb, tta=tta).depth
    if quality:
        from .refine import quality_refine

        disparity = quality_refine(rgb, disparity)
    # Use perceptually-normalized depth for 3D so it matches the B&W visualization.
    # Raw 1/disparity has huge dynamic range that flattens visible layers.
    depth = disparity_to_visual_depth(disparity)

    smoothed = smooth_depth(depth)
    dmax = float(disparity.max())
    finite_inf = np.isfinite(smoothed) & (smoothed > 0)
    not_sky = disparity > INFINITY_DISPARITY_RATIO * dmax if dmax > 0 else finite_inf
    valid = finite_inf & not_sky & ~discontinuity_mask(smoothed)
    hh, ww = smoothed.shape
    points, colors = depth_to_pointcloud(smoothed, intrinsics, rgb, valid)
    mesh = pointcloud_to_mesh(points, colors, ww, hh, valid)

    stem = src.stem
    ply_path = save_ply(points, colors, outdir / f"{stem}.ply")
    glb_path = save_glb(mesh, outdir / f"{stem}.glb")
    preview_path = outdir / f"{stem}-preview.png"
    Image.fromarray(render_preview(points, colors)).save(preview_path)

    result: PhotoResult = {
        "ply": str(ply_path),
        "glb": str(glb_path),
        "preview": str(preview_path),
        "points": int(len(points)),
        "seconds": time.perf_counter() - started,
    }
    return result, points, colors


def process_photo(
    image_path: str | Path,
    output_dir: str | Path | None = None,
    estimator: DepthEstimator | None = None,
    model_path: str | Path | None = None,
    tta: bool = False,
    ensemble: bool = False,
    quality: bool = False,
) -> PhotoResult:
    """Run the full pipeline on one photo; see :func:`process_photo_arrays`."""
    result, _, _ = process_photo_arrays(
        image_path, output_dir, estimator, model_path, tta, ensemble, quality
    )
    return result
