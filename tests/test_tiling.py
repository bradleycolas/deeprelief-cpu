"""Tiled inference, with a fake network: no model needed."""

import numpy as np
import pytest

from deeprelief.depth import DepthEstimator, DepthResult


@pytest.mark.parametrize("height,width", [(600, 900), (432, 768), (518, 700)])
def test_tiles_with_different_scales_blend_without_seams(height: int, width: int) -> None:
    ramp = np.linspace(0, 1, width)[None, :] + np.linspace(0, 1, height)[:, None]
    rgb = np.dstack([ramp] * 3)
    estimator = DepthEstimator.__new__(DepthEstimator)
    calls = []

    def fake(tile: np.ndarray) -> DepthResult:
        """Right shape, but every tile gets its own scale, offset and tilt."""
        k = len(calls) + 1
        calls.append(tile.shape)
        tilt = np.linspace(0, 0.3 * k, tile.shape[1]) ** 2
        return DepthResult(tile[..., 0] * k + 0.3 * k + tilt, (518, 518))

    estimator._predict_single = fake
    depth = estimator.predict(rgb).depth
    assert depth.shape == (height, width) and np.isfinite(depth).all()
    assert len(calls) > 1 and all(min(shape[:2]) <= 518 for shape in calls)
    # A seam is a step much larger than the slope around it.
    steps = np.abs(np.diff(depth, axis=1))[height // 2]
    assert steps.max() < 4 * np.median(steps)
