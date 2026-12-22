"""Camera intrinsics estimation.

A depth map becomes a 3D point cloud only through a pinhole camera model.
This module resolves intrinsics in order of trust:

1. EXIF focal length + sensor geometry, when the file actually contains both;
2. a documented field-of-view heuristic, clearly labeled as such.

Relative depth has no metric scale, so the heuristic only affects the *shape* of
the reconstruction (perspective strength), never a claimed real-world size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

# EXIF tag ids (Exif IFD). Named here because PIL exposes them as bare ints.
_TAG_FOCAL_LENGTH = 37386
_TAG_FOCAL_PLANE_X_RES = 41486
_TAG_FOCAL_PLANE_UNIT = 41488
_TAG_PIXEL_X_DIM = 40962

# FocalPlaneResolutionUnit -> millimeters.
_UNIT_TO_MM = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics in pixels, plus where the focal length came from."""

    fx: float
    fy: float
    cx: float
    cy: float
    source: str


def default_intrinsics(width: int, height: int, fov_deg: float = 60.0) -> CameraIntrinsics:
    """Heuristic intrinsics from a horizontal field of view.

    Assumes square pixels and a centered principal point. The 60-degree default
    matches a typical smartphone wide lens. This is a shape prior, not a
    measurement; it is recorded in ``source`` so downstream code never mistakes
    it for a calibration.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    if not 0.0 < fov_deg < 180.0:
        raise ValueError(f"fov must be in (0, 180) degrees, got {fov_deg}")
    fx = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    return CameraIntrinsics(
        fx=fx,
        fy=fx,
        cx=width / 2.0,
        cy=height / 2.0,
        source=f"heuristic-fov-{fov_deg:g}",
    )


def _to_float(value: object) -> float | None:
    """Best-effort conversion of an EXIF rational/int/float to float."""
    if value is None:
        return None
    try:
        return float(value)  # IFDRational, int, float all support float()
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def intrinsics_from_exif(image_path: str | Path) -> CameraIntrinsics | None:
    """Intrinsics from EXIF tags, or None when the tags are absent or unusable.

    Requires both the focal length and a recoverable sensor width
    (FocalPlaneXResolution + resolution unit). Most phone JPEGs carry the focal
    length but not the sensor geometry; in that case this honestly returns None
    instead of guessing, and the caller falls back to :func:`default_intrinsics`.
    """
    from PIL import Image
    from PIL.ExifTags import IFD

    try:
        with Image.open(image_path) as img:
            width, height = img.size
            exif = img.getexif()
            ifd = exif.get_ifd(IFD.Exif) if exif else {}
        focal_mm = _to_float(ifd.get(_TAG_FOCAL_LENGTH))
        fp_xres = _to_float(ifd.get(_TAG_FOCAL_PLANE_X_RES))
        fp_unit = ifd.get(_TAG_FOCAL_PLANE_UNIT, 2)
        sensor_px = _to_float(ifd.get(_TAG_PIXEL_X_DIM)) or float(width)
        if focal_mm is None or fp_xres is None or fp_xres == 0:
            return None
        try:
            unit_mm = _UNIT_TO_MM[int(fp_unit)]
        except (KeyError, TypeError, ValueError):
            return None
        sensor_width_mm = sensor_px / fp_xres * unit_mm
        if sensor_width_mm <= 0:
            return None
        fx = focal_mm / sensor_width_mm * width
        return CameraIntrinsics(fx=fx, fy=fx, cx=width / 2.0, cy=height / 2.0, source="exif")
    except Exception:
        # Best effort by contract: any unreadable file degrades to the heuristic.
        return None
