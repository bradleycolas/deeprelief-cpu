#!/usr/bin/env python3
"""DeepRelief CPU: one image to a depth map, distances in meters and a 3D model.

    python main.py                       local web interface
    python main.py photo.jpg             black-and-white depth map
    python main.py photo.jpg --color     also the color heat map of depth
    python main.py photo.jpg --distance  also distances in meters and 3D files

Everything runs on this computer. On Windows, replace `python` with `py`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"


def ensure_venv() -> None:
    """Continue inside .venv so that third-party packages can be imported."""
    if Path(sys.prefix).resolve() == VENV.resolve():
        return
    python = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        sys.stderr.write(
            "DeepRelief is not installed yet.\n"
            "  macOS:   python3 MacConfig.py\n"
            "  Windows: py WindowsConfig.py\n"
        )
        raise SystemExit(2)
    command = [str(python), str(ROOT / "main.py"), *sys.argv[1:]]
    if os.name == "nt":  # execv returns to the shell too early on Windows
        raise SystemExit(subprocess.run(command).returncode)
    os.execv(command[0], command)


def _pixel(text: str) -> tuple[float, float]:
    try:
        x, y = (float(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Y in pixels, got {text!r}") from None
    return x, y


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("photo", nargs="?", type=Path, help="image to process")
    parser.add_argument("-o", "--output", type=Path, help="output folder (default: next to it)")

    out = parser.add_argument_group("outputs")
    out.add_argument("--color", action="store_true", help="color heat map of depth")
    out.add_argument(
        "--distance", action="store_true", help="distances in meters, .ply and .glb files"
    )
    out.add_argument(
        "--measure",
        nargs=2,
        type=_pixel,
        metavar="X,Y",
        help="distance between two pixels of the image (implies --distance)",
    )
    out.add_argument("--portrait", action="store_true", help="portrait blur")
    out.add_argument("--fog", action="store_true", help="depth fog")
    out.add_argument("--tilt-shift", action="store_true", help="miniature effect")
    out.add_argument("--parallax", action="store_true", help="animated parallax GIF")

    how = parser.add_argument_group("processing")
    how.add_argument("--quality", action="store_true", help="object-aware refinement (slower)")
    how.add_argument("--tta", action="store_true", help="average with the mirrored image")
    how.add_argument("--ensemble", action="store_true", help="fuse with MiDaS")
    how.add_argument("--model", choices=("small", "base", "large"), default="small")
    how.add_argument(
        "--power",
        choices=("fast", "balanced", "precise"),
        default="balanced",
        help="effort spent on distances",
    )

    setup = parser.add_argument_group("models")
    setup.add_argument("--models", action="store_true", help="list models and their licenses")
    setup.add_argument("--install", nargs="+", metavar="NAME", help="install models or bundles")
    setup.add_argument("--accept-noncommercial", action="store_true", help=argparse.SUPPRESS)
    return parser


def run_installer(args: argparse.Namespace) -> int:
    command = [sys.executable, str(ROOT / "tools" / "install_models.py"), *(args.install or [])]
    if args.accept_noncommercial:
        command.append("--accept-noncommercial")
    return subprocess.run(command).returncode


def process(args: argparse.Namespace) -> None:
    from deeprelief import pipeline
    from deeprelief.metric import measure

    options = pipeline.Options(
        model=args.model,
        quality=args.quality,
        ensemble=args.ensemble,
        tta=args.tta,
        distance=args.distance or args.measure is not None,
        power=args.power,
    )
    photo = args.photo.expanduser().resolve()
    folder = (args.output or photo.parent).expanduser().resolve()
    scene = pipeline.analyze(photo, options)
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / photo.stem

    def out(suffix: str) -> Path:
        return stem.with_name(stem.name + suffix)

    print(f"Depth map:  {pipeline.save_depth_map(scene, out('_depth.png'))}")
    if args.color or options.distance:
        print(f"Color map:  {pipeline.save_color_map(scene, out('_depthcolor.png'))}")
    if options.distance:
        shape = pipeline.build_geometry(scene)
        ply, glb = pipeline.save_3d_files(scene, shape, stem)
        print(f"3D files:   {ply}\n            {glb}")
        print(f"3D preview: {pipeline.save_3d_preview(shape, out('-preview.png'))}")
    for name in pipeline.EFFECTS:
        if getattr(args, name.replace("-", "_")):
            print(f"Effect:     {pipeline.save_effect(scene, name, stem)}")
    if args.measure:
        width, height = scene.source_size
        a, b = ((x / width, y / height) for x, y in args.measure)
        result = measure(scene.depth_m, scene.intrinsics, a, b)
        print(
            f"Distance between the points: about {result.distance_m:.2f} m\n"
            f"Distance to the camera:      about {result.camera_to_a_m:.2f} m "
            f"and {result.camera_to_b_m:.2f} m (estimates)"
        )
    if options.distance and not scene.intrinsics.from_file:
        print(
            "Note: this file has no focal length, so distances are less reliable.\n"
            "      Use the original file from the camera if you have it."
        )
    print(f"Analyzed in {scene.seconds:.1f} s.")


def main(argv: list[str] | None = None) -> int:
    ensure_venv()
    os.environ.setdefault("DEEPRELIEF_MODELS", str(ROOT / "models"))
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.models or args.install:
        return run_installer(args)
    if args.photo is None:
        if len(sys.argv) > 1 and argv is None:
            parser.error("an image is required with these options")
        from deeprelief.server import serve_forever

        serve_forever(web_dir=ROOT / "web")
        return 0
    try:
        process(args)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
