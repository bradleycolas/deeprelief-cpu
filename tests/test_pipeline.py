"""Pipeline tests: the quality path with fake models (no downloads needed)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import deeprelief.edges
import deeprelief.ensemble
import deeprelief.masks
from deeprelief.pipeline import process_photo


class _FakeEnsemble:
    def __init__(self, da_v2_path=None) -> None:
        pass

    def predict(self, rgb: np.ndarray, tta: bool = False) -> SimpleNamespace:
        h, w = rgb.shape[:2]
        yy = np.linspace(0.2, 1.0, h, dtype=np.float32)[:, None]
        disp = np.repeat(yy, w, axis=1) * np.ones((h, w), dtype=np.float32)
        return SimpleNamespace(depth=disp)


class _FakeMasks:
    def predict(self, rgb: np.ndarray) -> SimpleNamespace:
        h, w = rgb.shape[:2]
        labels = np.ones((h, w), dtype=np.int32)
        labels[:, w // 2 :] = 2
        return SimpleNamespace(labels=labels, num_regions=2)


class _FakeEdges:
    def predict(self, rgb: np.ndarray) -> np.ndarray:
        return np.zeros(rgb.shape[:2], dtype=np.float32)


def test_process_photo_quality_with_fakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deeprelief.ensemble, "EnsembleEstimator", _FakeEnsemble)
    monkeypatch.setattr(deeprelief.masks, "MaskGenerator", _FakeMasks)
    monkeypatch.setattr(deeprelief.edges, "EdgeDetector", _FakeEdges)

    photo = tmp_path / "fake.jpg"
    Image.fromarray(np.full((60, 80, 3), 128, dtype=np.uint8)).save(photo)

    result = process_photo(photo, output_dir=tmp_path / "out", quality=True)
    assert result["points"] > 0
    assert Path(result["ply"]).exists()
    assert Path(result["glb"]).exists()
    assert Path(result["preview"]).exists()
