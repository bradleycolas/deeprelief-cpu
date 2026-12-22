"""Tests for deeprelief.camera. Pure math and honest EXIF fallback; no model needed."""

import math

import pytest
from PIL import Image

from deeprelief.camera import default_intrinsics, intrinsics_from_exif


def test_default_intrinsics_fov_90() -> None:
    k = default_intrinsics(100, 100, fov_deg=90.0)
    assert k.fx == pytest.approx(50.0)  # tan(45deg) == 1
    assert k.fy == pytest.approx(50.0)
    assert (k.cx, k.cy) == (50.0, 50.0)
    assert k.source == "heuristic-fov-90"


def test_default_intrinsics_fov_60() -> None:
    k = default_intrinsics(200, 100)
    assert k.fx == pytest.approx(100.0 / math.tan(math.radians(30.0)))
    assert k.source == "heuristic-fov-60"


@pytest.mark.parametrize("w,h", [(0, 10), (10, 0), (-5, 10)])
def test_default_intrinsics_rejects_bad_dimensions(w: int, h: int) -> None:
    with pytest.raises(ValueError):
        default_intrinsics(w, h)


@pytest.mark.parametrize("fov", [0.0, 180.0, -10.0, 200.0])
def test_default_intrinsics_rejects_bad_fov(fov: float) -> None:
    with pytest.raises(ValueError):
        default_intrinsics(100, 100, fov_deg=fov)


def test_exif_returns_none_without_tags(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "blank.png"
    Image.new("RGB", (32, 32), (255, 0, 0)).save(p)
    assert intrinsics_from_exif(p) is None


def test_exif_returns_none_for_missing_file(tmp_path) -> None:  # type: ignore[no-untyped-def]
    assert intrinsics_from_exif(tmp_path / "nope.jpg") is None


def test_from_file_tells_a_recorded_focal_from_an_estimate(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exif = Image.Exif()
    exif.get_ifd(34665)[41989] = 26  # FocalLengthIn35mmFilm
    path = tmp_path / "phone.jpg"
    Image.new("RGB", (40, 30)).save(path, exif=exif)
    recorded = intrinsics_from_exif(path)
    assert recorded is not None and recorded.from_file
    assert not default_intrinsics(40, 30).from_file
