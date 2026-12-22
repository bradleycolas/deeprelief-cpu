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
#: A preview is a thumbnail, not a measurement; this only bounds memory.
PREVIEW_MAX_POINTS = 400_000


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

    ``points`` are in the camera frame (Y down, Z forward).

    Vectorized painter via a z-buffer minimum: the image is deterministic, so
    previews are comparable across runs. Points beyond PREVIEW_MAX_POINTS are
    evenly subsampled first.

    The virtual camera starts where the photo was taken and turns around the
    median depth, so the subject fills the frame whatever lies far behind it.
    """
    img = np.full((height, width, 3), 17, dtype=np.uint8)
    pts = np.asarray(points, dtype=np.float64)
    col = np.asarray(colors, dtype=np.uint8)
    if len(pts) == 0:
        return img
    if len(pts) > PREVIEW_MAX_POINTS:
        idx = np.linspace(0, len(pts) - 1, PREVIEW_MAX_POINTS).astype(np.int64)
        pts, col = pts[idx], col[idx]

    dist = max(float(np.median(pts[:, 2])), 1e-6)
    centered = pts - np.array([0.0, 0.0, dist])
    focal = (min(width, height) / 2.0) / math.tan(math.radians(33.0))

    yaw, pitch = np.radians(-22.0), np.radians(12.0)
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
    depth_front = pr[:, 2] + 1.1 * dist
    ok = depth_front > 0.05 * dist
    pr, depth_front, col = pr[ok], depth_front[ok], col[ok]
    if len(pr) == 0:
        return img
    xp = (pr[:, 0] / depth_front * focal + width / 2.0).astype(np.int64)
    yp = (pr[:, 1] / depth_front * focal + height / 2.0).astype(np.int64)
    # Two-pixel splats, nearest point wins: no pinholes between samples.
    zbuf = np.full((height, width), np.inf, dtype=np.float64)
    for paint in (False, True):
        for dy in (0, 1):
            for dx in (0, 1):
                x, y = xp + dx, yp + dy
                inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
                x, y, z = x[inside], y[inside], depth_front[inside]
                if paint:
                    front = z <= zbuf[y, x]
                    img[y[front], x[front]] = col[inside][front]
                else:
                    np.minimum.at(zbuf, (y, x), z)
    return img
