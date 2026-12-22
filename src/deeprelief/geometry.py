"""Depth map -> 3D geometry. This module is DeepRelief' core contribution.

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
    sky/infinity — the signature of disparity (verified empirically 2026-10-19
    on near/far regions of 3 photos). Inversion is z = 1 / max(d, eps), with
    eps = 1% of the median positive value, so a single zero pixel cannot send
    the background to infinity. Scale stays arbitrary (relative depth).
    """
    d = np.asarray(disparity, dtype=np.float64)
    positive = d[d > 0]
    eps = 0.01 * float(np.median(positive)) if positive.size else 1e-6
    return (1.0 / np.maximum(d, eps)).astype(np.float32)


def disparity_to_visual_depth(
    disparity: np.ndarray,
    near: float = 1.0,
    far: float = 30.0,
) -> np.ndarray:
    """Convert disparity to depth for 3D visualization with perceptual stretching.

    The raw disparity has a huge dynamic range where buildings (d~0.5-1.5) and
    sky (d~0.02) collapse to the same far plane after 1/disparity. This applies
    histogram equalization (like the B&W visualization) to stretch mid-range
    differences, then maps to [near, far]. The result preserves the depth
    layers visible in the B&W image.

    Args:
        disparity: disparity-like values (larger = nearer), shape (H, W).
        near: 3D depth value for the closest disparity.
        far: 3D depth value for the farthest disparity.
    """
    from PIL import Image, ImageOps

    d = np.asarray(disparity, dtype=np.float64)
    valid_mask = d > 0.01 * d.max() if d.max() > 0 else d > 0
    valid = d[valid_mask]
    if valid.size < 10:
        return np.full_like(d, (near + far) / 2, dtype=np.float32)
    # Percentile normalization (robust to outliers)
    p2, p98 = np.percentile(valid, [2, 98])
    if p98 <= p2:
        return np.full_like(d, (near + far) / 2, dtype=np.float32)
    norm = np.clip((d - p2) / (p98 - p2), 0, 1)
    # Histogram equalization to stretch mid-range (like B&W viz)
    # Convert to 8-bit, equalize, back to float
    gray = (norm * 255).astype(np.uint8)
    eq = np.asarray(ImageOps.equalize(Image.fromarray(gray))).astype(np.float64) / 255.0
    # Map equalized [0,1] to depth [far, near] (0=far, 1=near)
    depth = far - eq * (far - near)
    # Keep invalid (sky) at far plane
    depth[~valid_mask] = far
    return depth.astype(np.float32)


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
