"""Tests for the guided-filter depth refinement."""

import numpy as np

from deeprelief.refine import guided_filter, refine_depth


def test_guided_filter_preserves_step_edge() -> None:
    """A depth step aligned with a guide edge survives; noise elsewhere is smoothed."""
    rng = np.random.default_rng(3)
    guide = np.zeros((40, 40, 3))
    guide[:, 20:] = 1.0
    src = np.zeros((40, 40))
    src[:, 20:] = 1.0
    src += rng.normal(0, 0.08, src.shape)
    out = guided_filter(guide, src, radius=4, eps=1e-3)
    # Interior noise reduced on both sides.
    assert out[:, 5:15].std() < src[:, 5:15].std()
    assert out[:, 25:35].std() < src[:, 25:35].std()
    # The step itself remains a step.
    assert out[:, 25:35].mean() - out[:, 5:15].mean() > 0.8


def test_refine_depth_blends() -> None:
    rgb = np.full((30, 30, 3), 120, dtype=np.uint8)
    disp = np.full((30, 30), 0.5, dtype=np.float32)
    out = refine_depth(rgb, disp, strength=0.0)
    assert np.allclose(out, disp)
    out2 = refine_depth(rgb, disp, strength=1.0)
    assert out2.shape == disp.shape
    assert np.allclose(out2, disp, atol=0.05)  # flat in, flat out


def test_consolidate_regions_flattens_noise_keeps_plane() -> None:
    """A slanted plane + noise: consolidation removes noise, keeps the slope."""
    from deeprelief.refine import consolidate_regions

    rng = np.random.default_rng(5)
    h, w = 60, 80
    yy, xx = np.mgrid[0:h, 0:w]
    plane = 0.3 + 0.4 * (xx / w) + 0.1 * (yy / h)
    disp = (plane + rng.normal(0, 0.02, (h, w))).astype(np.float32)
    labels = np.ones((h, w), dtype=np.int32)
    out = consolidate_regions(disp, labels, strength=0.8, min_area=100)
    # Residual noise against the true plane shrinks.
    assert np.abs(out - plane).mean() < np.abs(disp - plane).mean()
    # The overall slope is preserved (corner means stay ordered).
    assert out[:, -5:].mean() > out[:, :5].mean() + 0.2


def test_consolidate_regions_ignores_unassigned_pixels() -> None:
    from deeprelief.refine import consolidate_regions

    disp = np.random.default_rng(1).random((60, 80)).astype(np.float32)
    out = consolidate_regions(disp, np.zeros((60, 80), dtype=np.int32))
    assert np.allclose(out, disp)
