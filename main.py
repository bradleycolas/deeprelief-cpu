#!/usr/bin/env python3
"""DeepRelief entry point.

Relaunches itself inside `.venv` when started with the system Python, then:

- `python main.py`             -> local web UI (Three.js viewer) in the browser.
- `python main.py photo.jpg`   -> CLI: writes photo.ply, photo.glb and a preview PNG.
- `python main.py --help`      -> this help.

On Windows, replace `python` with `py`. Everything runs 100% locally.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
MODEL_PATH = ROOT / "models" / "depth_anything_v2_small.onnx"
WEB_DIR = ROOT / "web"


def _venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _in_venv() -> bool:
    try:
        return Path(sys.prefix).resolve() == VENV.resolve()
    except OSError:
        return False


def ensure_venv() -> None:
    """Re-exec inside .venv so the code below may import third-party packages."""
    if _in_venv():
        return
    launcher = _venv_python()
    if not launcher.exists():
        sys.stderr.write(
            "DeepRelief is not installed yet.\n"
            "  macOS:   python3 MacConfig.py\n"
            "  Windows: py WindowsConfig.py\n"
        )
        raise SystemExit(2)
    os.execv(str(launcher), [str(launcher), str(ROOT / "main.py"), *sys.argv[1:]])


def print_help() -> None:
    print(
        "Usage:\n"
        "  python main.py                 Start the local web UI.\n"
        "  python main.py photo.jpg       Process one photo -> photo.ply, photo.glb, preview PNG.\n"
        "  python main.py --help          Show this help.\n"
        "\nOptions (with a photo):\n"
        "  --ensemble     Use the DA-V2 + MiDaS ensemble (better depth, slower).\n"
        "  --tta          Test-time augmentation (flip averaging) for DA-V2.\n"
        "  --quality      Full quality chain: ensemble + TTA + MobileSAM region\n"
        "                 consolidation + TEED edge barrier (slow, sharpest).\n"
        "  --portrait     Also write photo_portrait.png (depth-based bokeh).\n"
        "  --fog          Also write photo_fog.png (depth haze).\n"
        "  --color        Also write photo_depthcolor.png (false-color depth map).\n"
        "  --parallax     Also write photo_3d.gif (animated parallax '3D photo').\n"
        "\nThe photo never leaves this computer. Model weights live in models/.\n"
        "(Windows: replace `python` with `py`.)"
    )


def main(argv: list[str]) -> int:
    ensure_venv()
    args = argv[1:]
    if not args:
        from deeprelief.server import serve_forever

        serve_forever(open_browser=True, model_path=MODEL_PATH, web_dir=WEB_DIR)
        return 0
    if args[0] in ("--help", "-h"):
        print_help()
        return 0

    flags = {a for a in args if a.startswith("--")}
    photos = [a for a in args if not a.startswith("--")]
    known = {"--ensemble", "--tta", "--quality", "--portrait", "--fog", "--parallax", "--color"}
    unknown = flags - known
    if unknown or len(photos) != 1:
        if unknown:
            print(f"Unknown option(s): {', '.join(sorted(unknown))}")
        print_help()
        return 2

    from deeprelief.pipeline import process_photo_arrays

    # Resolve against the invoking cwd: main.py must not depend on it later.
    photo = Path(photos[0])
    if not photo.is_absolute():
        photo = Path.cwd() / photo
    ensemble = "--ensemble" in flags
    tta = "--tta" in flags
    quality = "--quality" in flags
    result, _, _ = process_photo_arrays(
        photo, model_path=MODEL_PATH, ensemble=ensemble, tta=tta, quality=quality
    )
    print(f"Wrote:   {result['ply']}\nWrote:   {result['glb']}\nPreview: {result['preview']}")

    if flags & {"--portrait", "--fog", "--parallax", "--color"}:
        _write_effects(photo, ensemble=ensemble, tta=tta, flags=flags, quality=quality)
    return 0


def _write_effects(
    photo: Path, *, ensemble: bool, tta: bool, flags: set[str], quality: bool = False
) -> None:
    """Run the depth-based photo effects and write their outputs next to the photo."""
    import numpy as np
    from PIL import Image

    from deeprelief.camera import default_intrinsics
    from deeprelief.effects import colorize_depth, depth_fog, parallax_gif, portrait_blur
    from deeprelief.pipeline import fit_working_size

    rgb_full = np.asarray(Image.open(photo).convert("RGB"))
    h, w = rgb_full.shape[:2]
    rgb, _ = fit_working_size(rgb_full, default_intrinsics(w, h))

    if ensemble or quality:
        from deeprelief.ensemble import EnsembleEstimator

        disparity = EnsembleEstimator(da_v2_path=MODEL_PATH).predict(rgb, tta=tta or quality).depth
    else:
        from deeprelief.depth import DepthEstimator

        disparity = DepthEstimator(MODEL_PATH).predict(rgb, tta=tta).depth

    if quality:
        from deeprelief.refine import quality_refine

        disparity = quality_refine(rgb, disparity)

    stem = photo.with_suffix("")
    if "--portrait" in flags:
        out = stem.with_name(stem.name + "_portrait.png")
        Image.fromarray(portrait_blur(rgb, disparity)).save(out)
        print(f"Portrait: {out}")
    if "--fog" in flags:
        out = stem.with_name(stem.name + "_fog.png")
        Image.fromarray(depth_fog(rgb, disparity)).save(out)
        print(f"Fog:      {out}")
    if "--parallax" in flags:
        out = stem.with_name(stem.name + "_3d.gif")
        parallax_gif(rgb, disparity, str(out))
        print(f"3D photo: {out}")
    if "--color" in flags:
        out = stem.with_name(stem.name + "_depthcolor.png")
        Image.fromarray(colorize_depth(disparity)).save(out)
        print(f"Color depth: {out}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
