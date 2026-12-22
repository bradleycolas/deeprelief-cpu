"""Install models by feature: show the license, download, verify, export to ONNX.

    python tools/install_models.py --list
    python tools/install_models.py quality
    python tools/install_models.py distance --accept-noncommercial

Run it with the project's virtualenv Python. Finished steps are skipped.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys

from _common import MODELS, ROOT, download_verified

sys.path.insert(0, str(ROOT / "src"))

from deeprelief.catalog import BUNDLES, ModelSpec, describe, resolve  # noqa: E402


def confirm_noncommercial(specs: list[ModelSpec], accepted: bool) -> bool:
    """Non-commercial weights need an explicit yes, never a silent default."""
    restricted = [spec for spec in specs if not spec.commercial_use]
    if not restricted or accepted:
        return True
    names = ", ".join(spec.title for spec in restricted)
    if not sys.stdin.isatty():
        print(f"{names}: re-run with --accept-noncommercial to accept.", file=sys.stderr)
        return False
    answer = input(f"\n{names}: non-commercial use only. Accept these terms? [y/N] ")
    return answer.strip().lower() in {"y", "yes"}


def ensure_export_dependencies() -> None:
    needed = ("torch", "transformers", "timm", "onnx", "cv2")
    if all(importlib.util.find_spec(name) for name in needed):
        return
    print("installing export dependencies (torch, CPU) ...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "-e", f"{ROOT}[export]"], check=True
    )


def install(spec: ModelSpec) -> None:
    checkpoint = spec.checkpoint
    download_verified(checkpoint.url, MODELS / checkpoint.filename, checkpoint.sha256)
    ensure_export_dependencies()
    print(f"exporting {spec.title} to ONNX ...", flush=True)
    script, *arguments = spec.export
    done = subprocess.run(
        [sys.executable, str(ROOT / script), *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONWARNINGS": "ignore"},
    )
    if done.returncode != 0 or not spec.is_installed(MODELS):
        output = (done.stdout + done.stderr)[-2000:]
        raise RuntimeError(f"export failed for {spec.title}:\n{output}")


def print_catalog() -> None:
    for spec in resolve(["all"]):
        status = "installed" if spec.is_installed(MODELS) else "not installed"
        print(f"[{spec.key}] {describe(spec)}\n  status:  {status}\n")
    print("Bundles:")
    for name, keys in BUNDLES.items():
        print(f"  {name:<9} {', '.join(keys)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", help="bundles or models (see --list)")
    parser.add_argument("--list", action="store_true", help="show the catalog and exit")
    parser.add_argument(
        "--accept-noncommercial",
        action="store_true",
        help="accept the non-commercial terms of the selected models",
    )
    args = parser.parse_args(argv)
    if args.list or not args.names:
        print_catalog()
        return 0
    try:
        specs = resolve(args.names)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    pending = [spec for spec in specs if not spec.is_installed(MODELS)]
    if not pending:
        print("models: already installed.")
        return 0
    for spec in pending:
        print(describe(spec))
    if not confirm_noncommercial(pending, args.accept_noncommercial):
        print("Nothing was downloaded.", file=sys.stderr)
        return 1
    for spec in pending:
        try:
            install(spec)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as e:
            print(f"ERROR: {spec.title}: {e}", file=sys.stderr)
            return 1
        print(f"{spec.title}: ready.\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
