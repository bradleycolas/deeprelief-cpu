"""Depth map -> 3D geometry. This module is DeepRelief's core contribution.

Naive depth-to-mesh triangulates every pixel quad, which stretches "webs" between
foreground and background across depth discontinuities. Instead this module:

1. smooths the depth map with an edge-preserving filter (noise down, edges kept);
2. finds depth discontinuities from the depth gradient and drops every quad that
   crosses one *before* triangulation;
3. back-projects the surviving pixels through the pinhole model into a colored
   point cloud;
4. builds the mesh directly from the surviving quads (no Poisson, no black box).

All functions are pure numpy: no model, no network, fully testable.
"""

from __future__ import annotations

import numpy as np

from deeprelief.camera import CameraIntrinsics


def disparity_to_depth(disparity: np.ndarray) -> np.ndarray:
    """Convert disparity-like model output to depth-like values (larger = farther).

    The DA-V2 Small output decreases with distance and falls to ~0 on
    sky/infinity: the signature of disparity (verified empirically 2026-10-19
    on near/far regions of 3 photos). Inversion is z = 1 / max(d, eps), with
    eps = 1% of the median positive value, so a single zero pixel cannot send
    the background to infinity. Scale stays arbitrary (relative depth).
    """
    d = np.asarray(disparity, dtype=np.float64)
    positive = d[d > 0]
    eps = 0.01 * float(np.median(positive)) if positive.size else 1e-6
    return (1.0 / np.maximum(d, eps)).astype(np.float32)


def disparity_to_relief_depth(
    disparity: np.ndarray, near: float = 1.0, far: float = 8.0
) -> np.ndarray:
    """Unitless depth for the interactive preview, from relative disparity.

    The disparity range is mapped linearly onto [1/far, 1/near], then inverted.
    A plane in space is linear in disparity, so floors and walls stay flat;
    only the depth range is a convention, since a relative map has no scale.
    """
    d = np.asarray(disparity, dtype=np.float64)
    low, high = np.percentile(d, [1, 99])
    if high <= low:
        return np.full(d.shape, (near + far) / 2, dtype=np.float32)
    t = np.clip((d - low) / (high - low), 0.0, 1.2)
    return (1.0 / (1.0 / far + t * (1.0 / near - 1.0 / far))).astype(np.float32)


def occlusion_mask(depth: np.ndarray, ratio: float = 0.04) -> np.ndarray:
    """True where depth jumps by more than *ratio* of itself between neighbors.

    Relative to the local depth, so a 10 cm step matters at 1 m and not at
    50 m. A slanted surface has a steady slope and a real occlusion does not,
    so the second difference is tested along with the first.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        log_depth = np.log(np.asarray(depth, dtype=np.float64))
    log_depth = np.where(np.isfinite(log_depth), log_depth, 1e3)
    mask = np.zeros(log_depth.shape, dtype=bool)
    for axis in (0, 1):
        z = np.moveaxis(log_depth, axis, 0)
        out = np.moveaxis(mask, axis, 0)
        step = np.abs(np.diff(z, axis=0))
        bend = np.zeros_like(z)
        bend[1:-1] = np.abs(z[2:] - 2 * z[1:-1] + z[:-2])
        jump = (step > ratio) & (np.maximum(bend[1:], bend[:-1]) > ratio / 2)
        out[1:] |= jump
        out[:-1] |= jump
    return mask


def to_y_up(points: np.ndarray) -> np.ndarray:
    """Camera frame (Y down, Z forward) -> glTF frame (Y up, Z toward the viewer).

    A half turn about X: proportions and face orientation are unchanged.
    """
    return np.asarray(points) * np.array([1.0, -1.0, -1.0], dtype=np.float32)


def smooth_depth(depth: np.ndarray, diameter: int = 5, sigma_range: float = 0.1) -> np.ndarray:
    """Edge-preserving smoothing of a relative depth map (bilateral filter).

    Spatial weights are uniform over the window; range weights are Gaussian in
    depth difference, with sigma proportional to the map's own depth range, so
    the filter adapts to the arbitrary scale of relative depth. Flat areas are
    denoised while real edges survive for the discontinuity detector.
    """
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"expected 2D depth map, got shape {depth.shape}")
    if diameter < 1 or diameter % 2 == 0:
        raise ValueError(f"diameter must be a positive odd int, got {diameter}")
    depth_range = float(depth.max() - depth.min())
    sigma = max(sigma_range * depth_range, 1e-6)
    pad = diameter // 2
    padded = np.pad(depth, pad, mode="reflect")
    h, w = depth.shape
    n = diameter * diameter
    windows = np.empty((n, h, w), dtype=np.float32)
    k = 0
    for i in range(diameter):
        for j in range(diameter):
            windows[k] = padded[i : i + h, j : j + w]
            k += 1
    diff = windows - depth
    weights = np.exp(-0.5 * (diff / sigma) ** 2).astype(np.float32)
    return (weights * windows).sum(axis=0) / weights.sum(axis=0)


def joint_bilateral_upsample(
    low: np.ndarray,
    guide: np.ndarray,
    diameter: int = 5,
    sigma_color: float = 25.0,
    sigma_space: float = 1.5,
) -> np.ndarray:
    """Upsample a low-res depth map guided by a high-res RGB image.

    The low-res map is first bilinearly upsampled, then each high-res pixel is
    recomputed as a weighted average of its neighborhood: weights combine a
    spatial Gaussian and a color-similarity Gaussian from the guide image.
    Depth edges therefore snap to RGB edges instead of blurring across them
    (Kopf et al., "Joint Bilateral Upsampling", 2007).

    Args:
        low: (h_low, w_low) float depth map.
        guide: (h_high, w_high, 3) uint8 RGB image.
        diameter: filter window size (odd).
        sigma_color: color sigma in RGB units (0-255).
        sigma_space: spatial sigma in high-res pixels.
    """
    from PIL import Image

    low = np.asarray(low, dtype=np.float32)
    guide = np.asarray(guide, dtype=np.uint8)
    if guide.ndim != 3 or guide.shape[2] != 3:
        raise ValueError(f"guide must be (H, W, 3), got {guide.shape}")
    h, w = guide.shape[:2]
    if diameter < 1 or diameter % 2 == 0:
        raise ValueError(f"diameter must be a positive odd int, got {diameter}")

    # Bilinear base upsample
    high = np.asarray(Image.fromarray(low).resize((w, h), Image.BILINEAR), dtype=np.float32)

    # Spatial Gaussian kernel
    pad = diameter // 2
    ax = np.arange(-pad, pad + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    space_w = np.exp(-0.5 * (xx**2 + yy**2) / sigma_space**2).astype(np.float32)

    # Guide as float for color differences
    gf = guide.astype(np.float32)
    padded_high = np.pad(high, pad, mode="reflect")
    padded_guide = np.pad(gf, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

    num = np.zeros((h, w), dtype=np.float64)
    den = np.zeros((h, w), dtype=np.float64)
    k = 0
    for i in range(diameter):
        for j in range(diameter):
            win_depth = padded_high[i : i + h, j : j + w]
            win_guide = padded_guide[i : i + h, j : j + w, :]
            color_diff = np.linalg.norm(win_guide - gf, axis=2)
            color_w = np.exp(-0.5 * (color_diff / sigma_color) ** 2)
            wgt = space_w[i, j] * color_w
            num += wgt * win_depth
            den += wgt
            k += 1
    return (num / np.maximum(den, 1e-12)).astype(np.float32)


def discontinuity_mask(depth: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """Boolean (H, W) mask, True where the depth gradient exceeds *threshold*.

    The map is normalized by its own depth range first, so the threshold adapts
    to the arbitrary scale of relative depth instead of assuming meters.
    """
    depth = np.asarray(depth, dtype=np.float32)
    depth_range = float(depth.max() - depth.min())
    if depth_range <= 0:
        return np.zeros(depth.shape, dtype=bool)
    normalized = depth / depth_range
    gy, gx = np.gradient(normalized)
    return np.hypot(gx, gy) > threshold


def depth_to_pointcloud(
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    rgb: np.ndarray,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project a depth map to a colored point cloud.

    Returns ``(points, colors)``: ``points`` is (N, 3) float32 in a camera frame
    where +Z points away from the camera (x right, y down, like the image);
    ``colors`` is (N, 3) uint8. ``valid`` selects kept pixels in row-major
    order; non-finite and non-positive depths are always dropped.
    """
    depth = np.asarray(depth, dtype=np.float32)
    h, w = depth.shape
    if valid is None:
        mask = np.ones((h, w), dtype=bool)
    else:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != (h, w):
            raise ValueError(f"valid mask shape {mask.shape} != depth shape {(h, w)}")
    keep = mask & np.isfinite(depth) & (depth > 0)
    vs, us = np.nonzero(keep)
    z = depth[vs, us].astype(np.float64)
    x = (us.astype(np.float64) - intrinsics.cx) * z / intrinsics.fx
    y = (vs.astype(np.float64) - intrinsics.cy) * z / intrinsics.fy
    points = np.stack([x, y, z], axis=1).astype(np.float32)
    colors = np.asarray(rgb, dtype=np.uint8).reshape(h, w, 3)[vs, us]
    return points, colors


def pointcloud_to_mesh(
    points: np.ndarray,
    colors: np.ndarray,
    width: int,
    height: int,
    valid: np.ndarray,
) -> object:
    """Triangulate the surviving pixel quads into a vertex-colored mesh.

    ``valid`` is the (H, W) boolean grid used to build ``points``/``colors``;
    quads touching a dropped pixel are skipped, which is exactly what removes
    the foreground/background webs. Returns a trimesh.Trimesh (trimesh is
    imported lazily so numpy-only callers never pay for it).
    """
    import trimesh

    valid = np.asarray(valid, dtype=bool)
    if valid.shape != (height, width):
        raise ValueError(f"valid mask shape {valid.shape} != {(height, width)}")
    if len(points) != len(colors) or len(points) != int(valid.sum()):
        raise ValueError("points/colors/valid disagree on the vertex count")
    index = np.full((height, width), -1, dtype=np.int64)
    vs, us = np.nonzero(valid)
    index[vs, us] = np.arange(len(vs), dtype=np.int64)
    a = index[:-1, :-1]
    b = index[:-1, 1:]
    c = index[1:, :-1]
    d = index[1:, 1:]
    quad_ok = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    qi, qj = np.nonzero(quad_ok)
    # Winding chosen so face normals point toward the camera (-Z).
    faces = np.concatenate(
        [
            np.stack([a[qi, qj], c[qi, qj], b[qi, qj]], axis=1),
            np.stack([b[qi, qj], c[qi, qj], d[qi, qj]], axis=1),
        ]
    ).astype(np.int64)
    mesh = trimesh.Trimesh(
        vertices=np.asarray(points, dtype=np.float64),
        faces=faces,
        process=False,  # keep 1:1 vertex<->color mapping; merging would desync colors
    )
    rgba = np.column_stack(
        [np.asarray(colors, dtype=np.uint8), np.full(len(colors), 255, dtype=np.uint8)]
    )
    mesh.visual.vertex_colors = rgba
    return mesh


def depth_to_mesh(
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    rgb: np.ndarray,
    threshold: float = 0.05,
) -> object:
    """Depth map -> discontinuity-aware relief mesh, in one call."""
    smoothed = smooth_depth(np.asarray(depth, dtype=np.float32))
    valid = np.isfinite(smoothed) & (smoothed > 0) & ~discontinuity_mask(smoothed, threshold)
    h, w = smoothed.shape
    points, colors = depth_to_pointcloud(smoothed, intrinsics, rgb, valid)
    return pointcloud_to_mesh(points, colors, w, h, valid)
