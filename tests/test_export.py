"""Tests for deeprelief.export. Numpy/Pillow only; trimesh tests skip if absent."""

import numpy as np
import pytest

from deeprelief.export import render_preview, save_glb, save_ply


def _cloud(n=200):
    rng = np.random.RandomState(7)
    pts = rng.rand(n, 3).astype(np.float32)
    col = (rng.rand(n, 3) * 255).astype(np.uint8)
    return pts, col


def test_render_preview_shape_and_dtype():
    pts, col = _cloud()
    img = render_preview(pts, col, width=64, height=48)
    assert img.shape == (48, 64, 3)
    assert img.dtype == np.uint8


def test_render_preview_deterministic():
    pts, col = _cloud()
    assert (render_preview(pts, col) == render_preview(pts, col)).all()


def test_render_preview_empty_cloud():
    img = render_preview(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8))
    assert img.shape == (512, 512, 3)
    assert (img == 17).all()


def test_render_preview_actually_paints():
    pts, col = _cloud(5000)
    img = render_preview(pts, col)
    assert (img != 17).any()  # some pixels differ from the background


def test_save_ply_roundtrip(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    _ = trimesh
    pts, col = _cloud(50)
    p = save_ply(pts, col, tmp_path / "c.ply")
    assert p.is_file()
    back = trimesh.load(p, process=False)
    assert len(back.vertices) == 50


def test_save_glb_roundtrip(tmp_path):
    pytest.importorskip("trimesh")
    pytest.importorskip("deeprelief.geometry")
    from deeprelief.camera import default_intrinsics
    from deeprelief.geometry import depth_to_mesh

    d = np.full((8, 8), 2.0, dtype=np.float32)
    mesh = depth_to_mesh(d, default_intrinsics(8, 8), np.zeros((8, 8, 3), np.uint8))
    p = save_glb(mesh, tmp_path / "m.glb")
    assert p.is_file() and p.stat().st_size > 0
