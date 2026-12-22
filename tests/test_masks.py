"""Tests for MobileSAM mask utilities (model-free parts)."""

import numpy as np

from deeprelief.masks import _preprocess


def test_preprocess_shape_and_padding() -> None:
    rgb = np.full((100, 200, 3), 200, dtype=np.uint8)
    out = _preprocess(rgb)
    assert out.shape == (1, 3, 1024, 1024)
    # Long side 200 -> scaled to 1024 wide, 512 high; bottom half is padding.
    assert np.allclose(out[0, :, -1, :], 0.0, atol=1e-5)
    assert not np.allclose(out[0, :, 0, :], 0.0)
