"""PLY / GLB export and PNG preview rendering.

Writers go through trimesh (battle-tested PLY/GLB serialization); the preview is
rendered in pure numpy/Pillow with a simple pinhole projection so the CLI can
produce a thumbnail without pulling in a 3D engine.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

#: Cap for the preview renderer: beyond this the points are evenly subsampled.
#: A preview is a thumbnail, not a measurement; 40k splats are plenty.
PREVIEW_MAX_POINTS = 40_000


def save_ply(points: np.ndarray, colors: np.ndarray, path: str | Path) -> Path:
    """Write a vertex-colored point cloud as PLY."""
    import trimesh

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cloud = trimesh.points.PointCloud(
        vertices=np.asarray(points, dtype=np.float64),
        colors=np.asarray(colors, dtype=np.uint8),
    )
    cloud.export(out)
    return out


def save_glb(mesh: object, path: str | Path) -> Path:
    """Write a vertex-colored mesh as GLB (glTF binary)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out)  # type: ignore[union-attr]  # trimesh.Trimesh at runtime
    return out


def render_preview(
    points: np.ndarray,
    colors: np.ndarray,
    width: int = 512,
    height: int = 512,
) -> np.ndarray:
    """Render the point cloud to an RGB uint8 image from a 3/4 viewpoint.

    Vectorized painter via a z-buffer minimum: the image is deterministic, so
    previews are comparable across runs. Points beyond PREVIEW_MAX_POINTS are
    evenly subsampled first.

    Framing is robust on purpose: the cloud is centered on its median and the
    camera distance is fit to the 99th-percentile radius, so a few far outliers
    (background the infinity cut missed) cannot shrink the subject to a speck.
    """
    img = np.full((height, width, 3), 17, dtype=np.uint8)
    pts = np.asarray(points, dtype=np.float64)
    col = np.asarray(colors, dtype=np.uint8)
    if len(pts) == 0:
        return img
    if len(pts) > PREVIEW_MAX_POINTS:
        idx = np.linspace(0, len(pts) - 1, PREVIEW_MAX_POINTS).astype(np.int64)
        pts, col = pts[idx], col[idx]

    center = np.median(pts, axis=0)
    centered = pts - center
    radius = float(np.percentile(np.linalg.norm(centered, axis=1), 99))
    radius = max(radius, 1e-6)
    half_fov = math.radians(30.0)
    focal = (min(width, height) / 2.0) / math.tan(half_fov)
    dist = radius / math.tan(half_fov) * 1.15

    yaw, pitch = np.radians(-30.0), np.radians(-18.0)
    rot_y = np.array(
        [[np.cos(yaw), 0.0, np.sin(yaw)], [0.0, 1.0, 0.0], [-np.sin(yaw), 0.0, np.cos(yaw)]]
    )
    rot_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(pitch), -np.sin(pitch)],
            [0.0, np.sin(pitch), np.cos(pitch)],
        ]
    )
    pr = centered @ (rot_x @ rot_y).T
    depth_front = pr[:, 2] + dist
    ok = depth_front > 1e-6
    pr, depth_front, col = pr[ok], depth_front[ok], col[ok]
    if len(pr) == 0:
        return img
    xp = (pr[:, 0] / depth_front * focal + width / 2.0).astype(np.int64)
    yp = (-pr[:, 1] / depth_front * focal + height / 2.0).astype(np.int64)
    inside = (xp >= 0) & (xp < width) & (yp >= 0) & (yp < height)
    xp, yp, z, col = xp[inside], yp[inside], depth_front[inside], col[inside]
    if len(z) == 0:
        return img
    zbuf = np.full((height, width), np.inf, dtype=np.float64)
    np.minimum.at(zbuf, (yp, xp), z)
    visible = z <= zbuf[yp, xp] + 1e-9
    img[yp[visible], xp[visible]] = col[visible]
    return img
