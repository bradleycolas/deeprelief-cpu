"""Model-dependent tests: skipped unless the verified ONNX model is present.

The model is never committed; MacConfig.py / WindowsConfig.py download it.
"""

import numpy as np
import pytest

from deeprelief.depth import INPUT_SIZE, DepthEstimator, default_model_path, preprocess

MODEL = default_model_path()
needs_model = pytest.mark.skipif(not MODEL.is_file(), reason="model not downloaded")


def test_preprocess_shape():
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    t = preprocess(rgb)
    assert t.shape == (1, 3, INPUT_SIZE, INPUT_SIZE)
    assert t.dtype == np.float32


def test_preprocess_rejects_bad_input():
    with pytest.raises(ValueError):
        preprocess(np.zeros((10, 10), dtype=np.uint8))


@needs_model
def test_estimator_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        DepthEstimator(tmp_path / "nope.onnx")


@needs_model
def test_predict_returns_original_resolution():
    est = DepthEstimator(MODEL)
    rgb = (np.random.RandomState(3).rand(120, 160, 3) * 255).astype(np.uint8)
    res = est.predict(rgb)
    assert res.depth.shape == (120, 160)
    assert res.depth.dtype == np.float32
    assert np.isfinite(res.depth).all()


@needs_model
def test_tiled_handles_mixed_aspect() -> None:
    """Regression: an axis smaller than the tile must not crash tiling.

    NYU images are 640x480: width exceeds the 518 input, height does not.
    The old position computation produced an empty list for the short axis.
    """
    est = DepthEstimator(MODEL)
    for shape in [(480, 640, 3), (640, 480, 3), (300, 900, 3)]:
        img = np.random.randint(0, 255, shape, dtype=np.uint8)
        out = est.predict(img)
        assert out.depth.shape == shape[:2]
