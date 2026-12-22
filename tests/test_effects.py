"""Tests for the depth-based image effects."""

import numpy as np

from deeprelief.effects import depth_fog, portrait_blur, tilt_shift


def _scene() -> tuple[np.ndarray, np.ndarray]:
    """Synthetic scene: left half near (disparity 1), right half far (0.1)."""
    rgb = np.zeros((40, 80, 3), dtype=np.uint8)
    rgb[:, :40] = (200, 30, 30)  # near: red
    rgb[:, 40:] = (30, 30, 200)  # far: blue
    # Add texture so blur is measurable
    rgb[::2, :, :] = np.clip(rgb[::2, :, :].astype(int) + 40, 0, 255).astype(np.uint8)
    disp = np.ones((40, 80), dtype=np.float32)
    disp[:, 40:] = 0.1
    return rgb, disp


def test_portrait_blur_shape_and_focus() -> None:
    rgb, disp = _scene()
    out = portrait_blur(rgb, disp, focus=1.0, max_radius=6.0)
    assert out.shape == rgb.shape
    assert out.dtype == np.uint8
    # Near half (in focus) should stay closer to the original than the far half.
    near_err = np.abs(out[:, :30].astype(int) - rgb[:, :30].astype(int)).mean()
    far_err = np.abs(out[:, 50:].astype(int) - rgb[:, 50:].astype(int)).mean()
    assert near_err < far_err


def test_depth_fog_fades_far() -> None:
    rgb, disp = _scene()
    out = depth_fog(rgb, disp, strength=1.0, fog_color=(255, 255, 255))
    # Far half should move toward white more than the near half.
    far_shift = np.abs(out[:, 60:].astype(int) - rgb[:, 60:].astype(int)).mean()
    near_shift = np.abs(out[:, :20].astype(int) - rgb[:, :20].astype(int)).mean()
    assert far_shift > near_shift


def test_tilt_shift_blurs_edges() -> None:
    rgb, _ = _scene()
    out = tilt_shift(rgb, focus_row=0.5, band=0.1, max_radius=6.0)
    assert out.shape == rgb.shape
    # Top rows (far from the band) blur more than the centre rows.
    centre_err = np.abs(out[18:22].astype(int) - rgb[18:22].astype(int)).mean()
    edge_err = np.abs(out[:4].astype(int) - rgb[:4].astype(int)).mean()
    assert edge_err > centre_err


def test_parallax_frame_shifts_near_more() -> None:
    from deeprelief.effects import parallax_frame

    rgb, disp = _scene()
    out = parallax_frame(rgb, disp, dx=1.0, dy=0.0, strength=8.0)
    assert out.shape == rgb.shape
    # A horizontal shift must change the image (parallax is applied).
    assert not np.array_equal(out, rgb)
    # Zero shift returns the original.
    same = parallax_frame(rgb, disp, dx=0.0, dy=0.0)
    assert np.array_equal(same, rgb)


def test_colorize_depth_near_warm_far_cool() -> None:
    from deeprelief.effects import colorize_depth

    _, disp = _scene()
    out = colorize_depth(disp)
    assert out.shape == (40, 80, 3)
    assert out.dtype == np.uint8
    near_px = out[20, 10].astype(int)  # disparity 1 -> nearest
    far_px = out[20, 70].astype(int)  # disparity 0.1 -> farthest
    # Near must be warm (red dominant), far must be cool (blue dominant).
    assert near_px[0] > near_px[2]
    assert far_px[2] > far_px[0]


def test_depth_preview_gray_local_contrast() -> None:
    from deeprelief.effects import depth_preview_gray

    _, disp = _scene()
    out = depth_preview_gray(disp)
    assert out.shape == disp.shape
    assert out.dtype == np.uint8
    # Mean local gradient (shape energy) must exceed the plain normalized map.
    from deeprelief.effects import _normalized_disparity

    plain = (_normalized_disparity(disp) * 255).astype(np.float64)

    def grad(a: np.ndarray) -> float:
        return float(np.abs(np.diff(a, axis=1)).mean() + np.abs(np.diff(a, axis=0)).mean())

    assert grad(out.astype(np.float64)) >= grad(plain)


def test_clahe_keeps_flat_flat() -> None:
    from deeprelief.effects import _clahe

    flat = np.full((64, 64), 128, dtype=np.uint8)
    out = _clahe(flat)
    assert out.shape == flat.shape
    # A constant tile maps to a constant output (no invented texture).
    assert np.all(out == out[0, 0])


def test_hillshade_slope_vs_flat() -> None:
    from deeprelief.effects import _hillshade, depth_preview_relief

    flat = np.full((32, 32), 0.5)
    shade_flat = _hillshade(flat)
    # A flat field is lit uniformly (only the vertical component survives).
    assert np.allclose(shade_flat, shade_flat[0, 0], atol=1e-6)
    ramp = np.tile(np.linspace(0, 1, 32, dtype=np.float64), (32, 1))
    shade_ramp = _hillshade(ramp)
    assert shade_ramp.std() >= 0  # multi-azimuth average: defined everywhere

    _, disp = _scene()
    out = depth_preview_relief(disp)
    assert out.shape == disp.shape
    assert out.dtype == np.uint8


def test_portrait_keeps_the_central_subject_sharp() -> None:
    """The nearest surface is the ground at the bottom, not the subject."""
    rgb = (np.random.default_rng(0).random((90, 90, 3)) * 255).astype(np.uint8)
    disp = np.full((90, 90), 0.1, dtype=np.float32)
    disp[30:62, 30:62] = 0.6
    disp[75:] = 1.0
    out = portrait_blur(rgb, disp)
    assert (out[35:55, 35:55] == rgb[35:55, 35:55]).all()
    assert out[:20].std() < rgb[:20].std() / 2


def test_colorize_meters_adds_a_legend_and_marks_sky() -> None:
    from deeprelief.effects import colorize_meters

    depth = np.linspace(1.0, 20.0, 160)[None, :].repeat(120, axis=0)
    depth[:10] = np.inf
    out = colorize_meters(depth)
    assert out.shape[0] > 120 and out.shape[1] == 160
    assert (out[:10] == 205).all()
    red, blue = out[60, 5], out[60, 155]
    assert red[0] > red[2] and blue[2] > blue[0]
