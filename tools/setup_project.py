"""Project setup shared by MacConfig.py and WindowsConfig.py.

Standard library only: this runs on the system Python, before the virtualenv
exists. Creates ``.venv``, installs the pinned dependencies, then installs the
models of the requested features. Finished steps are skipped on a second run.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
INSTALL_MARKER = VENV / ".deeprelief-installed"
IS_WINDOWS = os.name == "nt"
PYTHON = "py" if IS_WINDOWS else "python3"

#: Range covered by the pinned wheels (see pyproject.toml).
MIN_PYTHON = (3, 12)
MAX_PYTHON = (3, 14)

VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


class SetupError(Exception):
    """Setup failed with a message the user can act on."""


def check_python(version: tuple[int, int] | None = None) -> None:
    found = version or sys.version_info[:2]
    if not MIN_PYTHON <= found <= MAX_PYTHON:
        raise SetupError(
            f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} to {MAX_PYTHON[0]}.{MAX_PYTHON[1]} "
            f"required, found {found[0]}.{found[1]}.\n"
            "Install a supported version from https://www.python.org/downloads/ and re-run."
        )


def check_internet() -> None:
    try:
        urllib.request.urlopen("https://pypi.org/simple/pip/", timeout=10).close()
    except urllib.error.URLError as e:
        if isinstance(e.reason, ssl.SSLCertVerificationError):
            hint = (
                "check the system date and any proxy"
                if IS_WINDOWS
                else "run /Applications/Python 3.x/Install Certificates.command"
            )
            raise SetupError(f"SSL certificate verification failed: {hint}, then re-run.") from e
        raise SetupError("Could not reach pypi.org. Connect to the internet and re-run.") from e


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def run(cmd: list[str], hint: str) -> None:
    # pip unpacks large wheels into the temp dir, which can be small: use the project.
    pip_tmp = ROOT / ".pip-tmp"
    pip_tmp.mkdir(exist_ok=True)
    env = {**os.environ, "TMPDIR": str(pip_tmp), "TEMP": str(pip_tmp), "TMP": str(pip_tmp)}
    try:
        subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, text=True, env=env)
    except subprocess.CalledProcessError as e:
        raise SetupError(f"{hint}\n--- output ---\n{(e.stdout + e.stderr)[-2000:]}") from e


def install_dependencies() -> None:
    if not venv_python().exists():
        print("venv: creating .venv ...", flush=True)
        run([sys.executable, "-m", "venv", str(VENV)], "Could not create the virtualenv.")
    fingerprint = "editable " + hashlib.sha256((ROOT / "pyproject.toml").read_bytes()).hexdigest()
    if INSTALL_MARKER.exists() and INSTALL_MARKER.read_text().strip() == fingerprint:
        print("dependencies: up to date.")
        return
    print("dependencies: installing pinned versions ...", flush=True)
    py = str(venv_python())
    run([py, "-m", "pip", "install", "--upgrade", "pip"], "Could not upgrade pip.")
    # Editable, so that an updated checkout is what actually runs.
    run([py, "-m", "pip", "install", "-e", ".[dev]"], "Dependency install failed.")
    INSTALL_MARKER.write_text(fingerprint)


def smoke_test() -> None:
    code = "import numpy, PIL, onnxruntime, trimesh, scipy, deeprelief.pipeline"
    done = subprocess.run(
        [str(venv_python()), "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    if done.returncode != 0:
        if "DLL load failed" in done.stderr:
            raise SetupError(
                "A package failed to load its native DLL. Install the Microsoft Visual C++ "
                f"Redistributable and re-run:\n  {VC_REDIST_URL}"
            )
        raise SetupError(f"Installed packages fail to import:\n{done.stderr[-2000:]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up DeepRelief CPU.")
    parser.add_argument(
        "--with",
        dest="extras",
        nargs="+",
        default=[],
        metavar="NAME",
        help="extra features or models: distance, base, large, all",
    )
    parser.add_argument(
        "--minimal", action="store_true", help="install the default depth model only"
    )
    parser.add_argument("--accept-noncommercial", action="store_true")
    args = parser.parse_args(argv)

    # Default: every feature whose models allow any use. Models limited to
    # non-commercial use are always an explicit choice.
    names = ["standard" if args.minimal else "quality", *args.extras]
    command = [str(venv_python()), str(ROOT / "tools" / "install_models.py"), *names]
    if args.accept_noncommercial:
        command.append("--accept-noncommercial")
    try:
        check_python()
        check_internet()
        install_dependencies()
        smoke_test()
        if subprocess.run(command, cwd=ROOT).returncode != 0:
            raise SetupError("Model installation did not finish (see above).")
    except SetupError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 1
    print(
        "\nReady.\n"
        f"  {PYTHON} main.py                       local web interface\n"
        f"  {PYTHON} main.py photo.jpg             depth map\n"
        f"  {PYTHON} main.py --install distance    add distances in meters (non-commercial)\n"
    )
    return 0
