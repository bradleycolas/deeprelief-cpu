"""Tests for deeprelief.geometry. Synthetic inputs only; no model needed."""

import numpy as np
import pytest

from deeprelief.camera import default_intrinsics
from deeprelief.geometry import (
    depth_to_mesh,
    depth_to_pointcloud,
    discontinuity_mask,
    disparity_to_depth,
    pointcloud_to_mesh,
    smooth_depth,
)


def test_disparity_to_depth_inverts_order():
    d = np.array([[4.0, 1.0]], dtype=np.float32)  # near, far (disparity-like)
    z = disparity_to_depth(d)
    assert z.shape == d.shape
    assert z[0, 0] < z[0, 1]  # larger = farther after conversion
    assert np.isfinite(z).all()


def test_disparity_to_depth_tolerates_zeros():
    d = np.array([[0.0, 2.0]], dtype=np.float32)
    z = disparity_to_depth(d)
    assert np.isfinite(z).all()
    assert z[0, 0] > z[0, 1]  # zero disparity (infinity) is farthest


def _plane(h=16, w=16, z=2.0):
    return np.full((h, w), z, dtype=np.float32)


def test_smooth_depth_keeps_flat_plane():
    d = smooth_depth(_plane())
    assert d == pytest.approx(_plane(), abs=1e-5)


def test_smooth_depth_rejects_even_diameter():
    with pytest.raises(ValueError):
        smooth_depth(_plane(), diameter=4)


def test_discontinuity_mask_finds_step_edge():
    d = _plane()
    d[:, 8:] = 5.0  # sharp step: near plane | far plane
    mask = discontinuity_mask(d)
    assert mask.shape == d.shape
    # the edge column(s) are flagged, flat interiors are not
    assert mask[:, 7:9].any()
    assert not mask[:, :5].any()
    assert not mask[:, 11:].any()


def test_discontinuity_mask_flat_is_empty():
    assert not discontinuity_mask(_plane()).any()


def test_pointcloud_projects_center_pixel():
    h, w = 8, 8
    k = default_intrinsics(w, h, fov_deg=90.0)  # fx = w/2 = 4, cx = 4
    pts, col = depth_to_pointcloud(_plane(h, w, z=2.0), k, np.zeros((h, w, 3), np.uint8))
    assert pts.shape == (64, 3)
    # pixel (u=4, v=4) is the principal point -> x = y = 0, z = 2
    center = pts[4 * w + 4]
    assert center == pytest.approx([0.0, 0.0, 2.0])
    # pixel (u=0, v=0): x = (0-4)*2/4 = -2
    assert pts[0] == pytest.approx([-2.0, -2.0, 2.0])


def test_pointcloud_drops_invalid_depths():
    d = _plane()
    d[0, 0] = 0.0
    d[1, 1] = np.nan
    d[2, 2] = np.inf
    k = default_intrinsics(16, 16)
    pts, _ = depth_to_pointcloud(d, k, np.zeros((16, 16, 3), np.uint8))
    assert len(pts) == 16 * 16 - 3


def test_pointcloud_rejects_bad_mask_shape():
    with pytest.raises(ValueError):
        depth_to_pointcloud(
            _plane(),
            default_intrinsics(16, 16),
            np.zeros((16, 16, 3), np.uint8),
            valid=np.ones((8, 8), bool),
        )


def test_mesh_skips_quads_on_discontinuity():
    pytest.importorskip("trimesh")
    # left half near (z=1), right half far (z=10): the seam quads must go.
    d = np.full((8, 8), 10.0, dtype=np.float32)
    d[:, :4] = 1.0
    k = default_intrinsics(8, 8)
    rgb = np.zeros((8, 8, 3), np.uint8)
    mesh = depth_to_mesh(d, k, rgb)
    n_valid = int((~discontinuity_mask(smooth_depth(d))).sum())
    assert len(mesh.vertices) == n_valid
    # full grid would be 2*7*7 = 98 faces; seam columns are gone
    assert len(mesh.faces) < 98
    assert len(mesh.faces) > 0


def test_mesh_vertex_colors_present():
    trimesh = pytest.importorskip("trimesh")
    _ = trimesh
    d = _plane(8, 8)
    k = default_intrinsics(8, 8)
    rgb = np.full((8, 8, 3), 200, dtype=np.uint8)
    mesh = depth_to_mesh(d, k, rgb)
    assert mesh.visual.vertex_colors is not None
    assert mesh.visual.vertex_colors.shape == (len(mesh.vertices), 4)


def test_pointcloud_to_mesh_rejects_count_mismatch():
    pytest.importorskip("trimesh")
    k_valid = np.ones((4, 4), bool)
    with pytest.raises(ValueError):
        pointcloud_to_mesh(np.zeros((5, 3), np.float32), np.zeros((5, 3), np.uint8), 4, 4, k_valid)
