"""Distances: anchoring, measuring, and the MoGe-2 post-processing."""

import numpy as np
import pytest

from deeprelief.camera import CameraIntrinsics
from deeprelief.metric import anchor_disparity, depth_at, measure
from deeprelief.moge import _normalized_view_plane_uv, _recover_focal_shift

CAMERA = CameraIntrinsics(fx=100.0, fy=100.0, cx=50.0, cy=40.0, source="test")


def _slanted_depth() -> np.ndarray:
    return np.linspace(2.0, 9.0, 100)[None, :].repeat(80, axis=0)


def test_anchor_recovers_meters_from_affine_disparity() -> None:
    truth = _slanted_depth()
    disparity = (1.0 / truth - 0.05) * 7.0
    assert anchor_disparity(disparity, truth) == pytest.approx(truth, rel=1e-3)


def test_anchor_ignores_outliers() -> None:
    truth = _slanted_depth()
    noisy = truth.copy()
    noisy[:12] *= 4.0  # 15% of the metric map is badly wrong
    result = anchor_disparity(1.0 / truth, noisy)
    assert result[20:] == pytest.approx(truth[20:], rel=0.02)


def test_anchor_keeps_unmeasurable_pixels_infinite() -> None:
    truth = _slanted_depth()
    metric = truth.copy()
    metric[:10] = np.inf
    result = anchor_disparity(1.0 / truth, metric)
    assert np.isinf(result[:10]).all() and np.isfinite(result[10:]).all()


def test_anchor_refuses_contradictory_or_empty_maps() -> None:
    truth = _slanted_depth()
    with pytest.raises(ValueError, match="disagree"):
        anchor_disparity(truth, truth)  # larger = farther is not a disparity
    with pytest.raises(ValueError, match="no measurable"):
        anchor_disparity(1.0 / truth, np.full_like(truth, np.inf))


def test_measure_known_length() -> None:
    depth = np.full((80, 100), 3.0)
    result = measure(depth, CAMERA, (0.5, 0.5), (0.9, 0.5))
    assert result.distance_m == pytest.approx(1.2)  # 40 px * 3 m / 100 px
    assert result.camera_to_a_m == pytest.approx(3.0)
    assert result.camera_to_b_m == pytest.approx(np.hypot(3.0, 1.2))  # line of sight


def test_depth_at_rejects_sky_and_outside() -> None:
    depth = np.full((80, 100), np.inf)
    with pytest.raises(ValueError, match="no measurable"):
        depth_at(depth, 0.5, 0.5)
    with pytest.raises(ValueError, match="outside"):
        depth_at(depth, 1.2, 0.5)
    with pytest.raises(ValueError, match="outside"):
        depth_at(depth, float("nan"), 0.5)


@pytest.mark.parametrize("known", [True, False])
def test_focal_and_shift_recovery(known: bool) -> None:
    """Project a synthetic scene with a known focal and shift, then recover both."""
    h, w, focal, shift = 90, 120, 1.4, 0.8
    uv = _normalized_view_plane_uv(w, h)
    z = 2.0 + 0.5 * np.sin(np.linspace(0, 6, w))[None, :].repeat(h, axis=0)
    points = np.dstack([uv * z[..., None] / focal, z - shift])
    mask = np.ones((h, w), dtype=bool)
    found = _recover_focal_shift(points, mask, focal if known else None)
    assert found == pytest.approx((shift, focal), rel=1e-2)
