"""Depth-based image effects for DeepRelief.

These effects use the estimated disparity map (larger = nearer) to transform
the source photo, without any 3D reconstruction:

- :func:`portrait_blur`: smartphone-style portrait mode: keep a focal band
  sharp, progressively blur everything farther (and slightly nearer).
- :func:`depth_fog`: atmospheric haze that grows with distance.
- :func:`tilt_shift`: miniature effect: sharp horizontal band, blur elsewhere.

All functions take (rgb uint8 (H, W, 3), disparity float32 (H, W)) and return
an RGB uint8 image of the same shape. Pure numpy + PIL, fully testable.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _normalized_disparity(disparity: np.ndarray) -> np.ndarray:
    """Normalize disparity to [0, 1] robustly (p2/p98), 1 = nearest."""
    d = np.asarray(disparity, dtype=np.float64)
    valid = d[d > 0]
    if valid.size < 10:
        return np.zeros(d.shape, dtype=np.float64)
    p2, p98 = np.percentile(valid, [2, 98])
    if p98 <= p2:
        return np.zeros(d.shape, dtype=np.float64)
    return np.clip((d - p2) / (p98 - p2), 0, 1)


def _pyramid_blend(rgb: np.ndarray, blur_amount: np.ndarray, max_radius: float) -> np.ndarray:
    """Blend progressively blurred copies of ``rgb`` per-pixel.

    ``blur_amount`` is in [0, 1]: 0 keeps the pixel sharp, 1 takes it from the
    most-blurred copy. Intermediate values cross-fade between blur levels,
    which avoids the banding of a hard switch.
    """
    levels = 5
    amount = np.clip(np.asarray(blur_amount, dtype=np.float64), 0, 1) * (levels - 1)
    lo = np.floor(amount).astype(np.int32)
    hi = np.minimum(lo + 1, levels - 1)
    frac = (amount - lo)[..., None]

    base = Image.fromarray(rgb)
    copies = []
    for i in range(levels):
        radius = max_radius * i / (levels - 1) if levels > 1 else 0.0
        if radius <= 0:
            copies.append(rgb.astype(np.float64))
        else:
            blurred = base.filter(ImageFilter.GaussianBlur(radius))
            copies.append(np.asarray(blurred, dtype=np.float64))
    stacked = np.stack(copies, axis=0)  # (levels, H, W, 3)

    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    low = stacked[lo, yy, xx]
    high = stacked[hi, yy, xx]
    return np.clip(low * (1 - frac) + high * frac, 0, 255).astype(np.uint8)


# Anchor stops of the depth colormap (t, RGB 0-255), spectral family:
# deep violet (far) -> blue -> cyan -> green -> yellow -> orange -> red (near).
_DEPTH_STOPS = (
    (0.00, (38, 20, 92)),
    (0.15, (48, 72, 190)),
    (0.30, (20, 140, 200)),
    (0.45, (10, 190, 160)),
    (0.60, (80, 205, 60)),
    (0.75, (230, 200, 30)),
    (0.88, (245, 120, 20)),
    (1.00, (200, 25, 15)),
)


def _depth_colormap(t: np.ndarray) -> np.ndarray:
    """Map t in [0, 1] to RGB in [0, 1] by linear interpolation of the stops."""
    t = np.clip(t, 0.0, 1.0)
    ts = np.array([s[0] for s in _DEPTH_STOPS])
    colors = np.array([s[1] for s in _DEPTH_STOPS], dtype=np.float64) / 255.0
    idx = np.searchsorted(ts, t, side="right") - 1
    idx = np.clip(idx, 0, len(ts) - 2)
    t0, t1 = ts[idx], ts[idx + 1]
    frac = ((t - t0) / (t1 - t0))[..., None]
    return colors[idx] * (1 - frac) + colors[idx + 1] * frac


def colorize_depth(disparity: np.ndarray) -> np.ndarray:
    """False-color depth map: near is warm (red), far is cool (dark blue).

    Same robust p2/p98 normalization as the grayscale preview, so the color
    version and the B&W version always agree. No units are implied: this is a
    relative-depth visualization, not a measurement.
    """
    nd = _normalized_disparity(disparity)
    rgb = _depth_colormap(nd)
    return (rgb * 255).astype(np.uint8)


#: Candidate graduations of the metric legend, in meters.
_LEGEND_TICKS = (0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30, 50, 80)
#: Finer ones, for scenes too shallow to show three of the above.
_LEGEND_FINE_TICKS = (0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8)


def colorize_meters(depth_m: np.ndarray) -> np.ndarray:
    """Color heat map graduated in meters, with its legend below the image.

    Same palette as :func:`colorize_depth` on a logarithmic scale, so near
    distances stay readable. Pixels that cannot be measured are neutral gray.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    finite = np.isfinite(depth) & (depth > 0)
    if not finite.any():
        raise ValueError("no measurable surface in this image")
    near, far = np.percentile(depth[finite], [1, 99])
    far = max(far, near * 1.5)
    span = np.log(far / near)

    def shade(z: np.ndarray) -> np.ndarray:
        return (_depth_colormap(1.0 - np.log(z / near) / span) * 255).astype(np.uint8)

    h, w = depth.shape
    unit = max(8, round(max(h, w) / 64))  # everything below scales with the image
    margin, bar, footer = 2 * unit, unit, 5 * unit
    canvas = np.full((h + footer, w, 3), 255, dtype=np.uint8)
    canvas[:h][finite] = shade(np.clip(depth[finite], near, far))
    canvas[:h][~finite] = 205
    ramp = near * np.exp(np.linspace(0, span, w - 2 * margin))
    canvas[h + unit : h + unit + bar, margin : w - margin] = shade(ramp)

    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=1.5 * unit)
    ticks = [tick for tick in _LEGEND_TICKS if near <= tick <= far]
    if len(ticks) < 3:
        fine = [tick for tick in _LEGEND_FINE_TICKS if near <= tick <= far]
        ticks = max(ticks, fine, key=len)
    occupied = -np.inf
    for tick in ticks:
        x = margin + np.log(tick / near) / span * (w - 2 * margin)
        label = f"{tick:g} m"
        half = draw.textlength(label, font=font) / 2
        left = min(max(x - half, 2), w - 2 * half - 2)
        if left < occupied + unit:
            continue
        draw.line([(x, h + unit + bar), (x, h + unit + 1.5 * bar)], fill=(60, 60, 60), width=1)
        draw.text((left, h + unit + 1.6 * bar), label, fill=(30, 30, 30), font=font)
        occupied = left + 2 * half
    return np.asarray(image)


def _clahe(gray: np.ndarray, tiles: int = 8, clip_limit: float = 0.01) -> np.ndarray:
    """Contrast-Limited Adaptive Histogram Equalization (numpy, no OpenCV).

    The image is split into a ``tiles`` x ``tiles`` grid; each tile gets its
    own histogram equalization (with histogram clipping to avoid noise
    blow-up), and tile results are blended bilinearly so no seams show.
    Unlike global equalization, this lifts local contrast: shapes inside a
    mostly-dark or mostly-bright region stay distinguishable.
    """
    h, w = gray.shape
    th, tw = int(np.ceil(h / tiles)), int(np.ceil(w / tiles))
    # Pad to a multiple of the tile size by edge replication.
    pad_h, pad_w = th * tiles - h, tw * tiles - w
    padded = np.pad(gray, ((0, pad_h), (0, pad_w)), mode="edge")
    clip_count = max(1, int(clip_limit * th * tw))

    # Per-tile lookup tables.
    luts = np.empty((tiles, tiles, 256), dtype=np.float64)
    for i in range(tiles):
        for j in range(tiles):
            tile = padded[i * th : (i + 1) * th, j * tw : (j + 1) * tw]
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
            excess = np.maximum(hist - clip_count, 0).sum()
            hist = np.minimum(hist, clip_count) + excess / 256.0
            cdf = np.cumsum(hist)
            luts[i, j] = cdf / cdf[-1] * 255.0

    # Bilinear blend of the four neighbouring tile LUTs per pixel.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    gy = np.clip(yy / th - 0.5, 0, tiles - 1)
    gx = np.clip(xx / tw - 0.5, 0, tiles - 1)
    i0 = np.floor(gy).astype(np.int32)
    j0 = np.floor(gx).astype(np.int32)
    i1 = np.minimum(i0 + 1, tiles - 1)
    j1 = np.minimum(j0 + 1, tiles - 1)
    fy = gy - i0
    fx = gx - j0
    vals = gray.astype(np.int32)
    top = luts[i0, j0, vals] * (1 - fx) + luts[i0, j1, vals] * fx
    bottom = luts[i1, j0, vals] * (1 - fx) + luts[i1, j1, vals] * fx
    out = top * (1 - fy) + bottom * fy
    return np.clip(out, 0, 255).astype(np.uint8)


def depth_preview_gray(disparity: np.ndarray, sharpen: float = 0.5) -> np.ndarray:
    """Grayscale depth preview tuned for shape legibility.

    Robust p2/p98 normalization, then CLAHE for local contrast, then a mild
    unsharp mask so depth edges read crisply. Same disparity in, better
    shapes out; the underlying data is unchanged.
    """
    nd = _normalized_disparity(disparity)
    gray = (nd * 255).astype(np.uint8)
    equalized = _clahe(gray)
    if sharpen > 0:
        blurred = np.asarray(
            Image.fromarray(equalized).filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float64
        )
        sharp = equalized.astype(np.float64) + sharpen * (equalized.astype(np.float64) - blurred)
        equalized = np.clip(sharp, 0, 255).astype(np.uint8)
    return equalized


def _hillshade(height: np.ndarray, z_factor: float = 6.0) -> np.ndarray:
    """Multi-directional hillshade of a height field, in [0, 1].

    Surface normals come from the height gradient; the surface is lit from
    four azimuths (45/135/225/315 deg, 45 deg altitude) and averaged, the
    standard trick from topographic mapping: slopes facing a light brighten,
    slopes facing away darken, with no single-direction bias. This is what
    makes terrain shapes readable on paper maps.
    """
    gy, gx = np.gradient(height.astype(np.float64))
    gx *= z_factor
    gy *= z_factor
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx, ny, nz = -gx * inv, gy * inv, inv  # y down in image space
    altitude = np.radians(45.0)
    shade = np.zeros(height.shape, dtype=np.float64)
    for az_deg in (45.0, 135.0, 225.0, 315.0):
        az = np.radians(az_deg)
        lx = np.cos(altitude) * np.sin(az)
        ly = -np.cos(altitude) * np.cos(az)
        lz = np.sin(altitude)
        shade += np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    return shade / 4.0


def depth_preview_relief(disparity: np.ndarray, relief_strength: float = 0.55) -> np.ndarray:
    """Grayscale depth preview with topographic relief shading.

    The CLAHE preview (local contrast) multiplied by a multi-directional
    hillshade of the depth surface: flat areas keep their depth brightness,
    slopes and shape boundaries gain a light/shadow modelling that makes
    objects read as volumes instead of flat silhouettes.
    """
    nd = _normalized_disparity(disparity)
    base = depth_preview_gray(disparity).astype(np.float64) / 255.0
    # Hillshade on a lightly smoothed height field so pixel noise is not lit.
    smooth = (
        np.asarray(
            Image.fromarray((nd * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)),
            dtype=np.float64,
        )
        / 255.0
    )
    shade = _hillshade(smooth, z_factor=10.0)
    light = (1.0 - relief_strength) + relief_strength * shade * 2.0
    out = np.clip(base * light, 0, 1)
    return (out * 255).astype(np.uint8)


def _subject_focus(nd: np.ndarray) -> float:
    """Normalized disparity of the main subject: what stands in the center.

    The nearest surface is usually the ground, not the subject, so the focus
    is read from the central area, leaning toward its nearer half.
    """
    h, w = nd.shape
    center = nd[int(h * 0.35) : int(h * 0.65) + 1, int(w * 0.35) : int(w * 0.65) + 1]
    return float(np.percentile(center, 60))


def portrait_blur(
    rgb: np.ndarray,
    disparity: np.ndarray,
    focus: float | None = None,
    max_radius: float = 12.0,
    depth_of_field: float = 0.12,
) -> np.ndarray:
    """Portrait mode: sharp subject, blurred background.

    ``focus`` is the normalized disparity (0 far, 1 near) kept sharp; None
    focuses on the subject in the center of the image. Everything within
    ``depth_of_field`` of the focus stays sharp. Beyond, the background blurs
    up to ``max_radius`` and the foreground at half strength.
    """
    nd = _normalized_disparity(disparity)
    if focus is None:
        focus = _subject_focus(nd)
    behind = np.clip((focus - nd - depth_of_field) / max(focus - depth_of_field, 0.1), 0, 1)
    front = np.clip((nd - focus - depth_of_field) / max(1 - focus - depth_of_field, 0.1), 0, 1)
    return _pyramid_blend(rgb, behind + 0.5 * front, max_radius)


def depth_fog(
    rgb: np.ndarray,
    disparity: np.ndarray,
    strength: float = 0.7,
    fog_color: tuple[int, int, int] = (210, 215, 220),
) -> np.ndarray:
    """Atmospheric haze: distant regions fade toward ``fog_color``.

    ``strength`` in [0, 1] scales how much the farthest plane is fogged.
    """
    nd = _normalized_disparity(disparity)
    haze = (1.0 - nd) * float(np.clip(strength, 0, 1))  # far = hazy
    fog = np.asarray(fog_color, dtype=np.float64)
    out = rgb.astype(np.float64) * (1 - haze[..., None]) + fog * haze[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def tilt_shift(
    rgb: np.ndarray,
    focus_row: float = 0.5,
    band: float = 0.25,
    max_radius: float = 10.0,
) -> np.ndarray:
    """Miniature effect: a horizontal band stays sharp, the rest blurs.

    ``focus_row`` is the band centre as a fraction of image height, ``band``
    its half-height as a fraction. Purely geometric (no depth needed), kept
    here because it pairs naturally with the depth effects.
    """
    h = rgb.shape[0]
    rows = np.linspace(0, 1, h, dtype=np.float64)
    dist = np.abs(rows - focus_row)
    amount_1d = np.clip((dist - band) / max(1e-6, 0.5 - band), 0, 1)
    amount = np.repeat(amount_1d[:, None], rgb.shape[1], axis=1)
    return _pyramid_blend(rgb, amount, max_radius)


def parallax_frame(
    rgb: np.ndarray,
    disparity: np.ndarray,
    dx: float,
    dy: float,
    strength: float = 12.0,
) -> np.ndarray:
    """One frame of a "3D photo" animation: virtual camera shifted by (dx, dy).

    Pixels are displaced proportionally to their normalized disparity: near
    content moves more than far content, producing motion parallax. ``dx`` and
    ``dy`` are in [-1, 1] (fraction of ``strength`` pixels at the nearest
    plane). Vacated borders are filled by edge replication.
    """
    nd = _normalized_disparity(disparity)
    h, w = nd.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # Source coordinates: to render the shifted view, sample each output
    # pixel from where its content came from (inverse warp).
    src_x = xx + dx * strength * nd
    src_y = yy + dy * strength * nd
    src_x = np.clip(src_x, 0, w - 1)
    src_y = np.clip(src_y, 0, h - 1)

    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (src_x - x0)[..., None]
    fy = (src_y - y0)[..., None]

    img = rgb.astype(np.float64)
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    out = top * (1 - fy) + bottom * fy
    return np.clip(out, 0, 255).astype(np.uint8)


def parallax_gif(
    rgb: np.ndarray,
    disparity: np.ndarray,
    path: str,
    frames: int = 24,
    amplitude: float = 1.0,
    strength: float = 12.0,
    duration_ms: int = 60,
) -> None:
    """Write an animated GIF that orbits the viewpoint in a small circle.

    The camera path is a closed loop (cos/sin), so the GIF loops seamlessly.
    """
    imgs = []
    for i in range(frames):
        t = 2 * np.pi * i / frames
        frame = parallax_frame(
            rgb,
            disparity,
            dx=float(np.cos(t)) * amplitude,
            dy=float(np.sin(t)) * amplitude * 0.4,
            strength=strength,
        )
        imgs.append(Image.fromarray(frame))
    imgs[0].save(
        path,
        save_all=True,
        append_images=imgs[1:],
        duration=duration_ms,
        loop=0,
    )
