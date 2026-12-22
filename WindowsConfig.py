#!/usr/bin/env python3
"""Windows setup for DeepRelief. Standard library only.

No third-party import may happen before the install step below. This script
creates `.venv`, installs the pinned dependencies from `pyproject.toml`,
downloads and verifies the model (official URL + SHA-256, fallback mirror),
exports the verified ONNX, then prints the next command.

Idempotent: re-running skips finished work and reinstalls only when
`pyproject.toml` changed since the last install.

Run with:  py WindowsConfig.py
"""

from __future__ import annotations

import hashlib
import os
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
INSTALL_MARKER = VENV / ".deeprelief-install.sha256"
MODELS_DIR = ROOT / "models"

MIN_PYTHON = (3, 10)

# Model release constants (official URLs, SHA-256) live in tools/download_model.py,
# the single place that downloads and verifies the checkpoint. This config only
# orchestrates: download -> export ONNX -> verify.
ONNX_NAME = "depth_anything_v2_small.onnx"

VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


class SetupError(Exception):
    """Setup failed with a message the user can act on."""


def check_python() -> None:
    if sys.version_info < MIN_PYTHON:
        raise SetupError(
            f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ required, "
            f"found {sys.version.split()[0]}.\n"
            "Install it from https://www.python.org/downloads/windows/ "
            "(tick 'Add python.exe to PATH'), then re-run:  py WindowsConfig.py"
        )


def check_internet() -> None:
    try:
        urllib.request.urlopen("https://pypi.org/simple/", timeout=10).close()
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", e)
        if isinstance(reason, ssl.SSLCertVerificationError):
            raise SetupError(
                "SSL certificate verification failed. This is unusual on Windows; "
                "check that the system date/time is correct and that no proxy "
                "interferes, then re-run."
            ) from e
        raise SetupError(
            "No internet connection (could not reach pypi.org).\n"
            "Connect to the internet and re-run:  py WindowsConfig.py"
        ) from e


def venv_python() -> Path:
    return VENV / "Scripts" / "python.exe"


def run(cmd: list[str], hint: str) -> None:
    # pip unpacks large wheels (torch) into the temp dir; on machines with a
    # small /tmp this fails with "No space left on device". Point pip at a
    # directory under the project instead.
    pip_tmp = ROOT / ".pip-tmp"
    pip_tmp.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["TMPDIR"] = str(pip_tmp)
    env["TEMP"] = str(pip_tmp)
    env["TMP"] = str(pip_tmp)
    try:
        subprocess.run(
            cmd,
            check=True,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
    except subprocess.CalledProcessError as e:
        raise SetupError(f"{hint}\n--- output ---\n{e.stderr[-2000:]}") from e
    except FileNotFoundError as e:
        raise SetupError(f"{hint}\nCommand not found: {cmd[0]}") from e


def ensure_venv() -> None:
    if venv_python().exists():
        print("venv: already exists, skipping creation.")
        return
    print("venv: creating .venv ...")
    run([sys.executable, "-m", "venv", str(VENV)], "Could not create the virtualenv.")


def pyproject_hash() -> str:
    return hashlib.sha256((ROOT / "pyproject.toml").read_bytes()).hexdigest()


def install_deps() -> None:
    if INSTALL_MARKER.exists() and INSTALL_MARKER.read_text().strip() == pyproject_hash():
        print("deps: pyproject.toml unchanged, skipping install.")
        return
    py = str(venv_python())
    print("deps: upgrading pip ...")
    run([py, "-m", "pip", "install", "--upgrade", "pip"], "Could not upgrade pip.")
    print("deps: installing pinned dependencies (this can take a few minutes) ...")
    run([py, "-m", "pip", "install", ".[dev]"], "Dependency install failed.")
    INSTALL_MARKER.write_text(pyproject_hash())
    print("deps: installed.")


def ensure_model() -> Path:
    """Return the verified ONNX path, downloading/exporting only what is missing."""
    MODELS_DIR.mkdir(exist_ok=True)
    onnx_path = MODELS_DIR / ONNX_NAME
    if onnx_path.exists():
        print(f"model: {ONNX_NAME} already present, skipping.")
        return onnx_path
    print("model: downloading and verifying the official checkpoint ...")
    run(
        [sys.executable, "tools/download_model.py", "--models-dir", str(MODELS_DIR)],
        "Model download or verification failed.",
    )
    py = str(venv_python())
    print("model: installing export dependencies (torch, CPU-only) ...")
    run([py, "-m", "pip", "install", ".[export]"], "Could not install export dependencies.")
    print("model: exporting ONNX and checking parity ...")
    run(
        [py, "tools/export_onnx.py", "--models-dir", str(MODELS_DIR)],
        "ONNX export or parity check failed.",
    )
    print(f"model: {ONNX_NAME} ready.")
    return onnx_path


def smoke_test() -> None:
    py = str(venv_python())
    try:
        subprocess.run(
            [py, "-c", "import numpy, PIL, onnxruntime, trimesh, scipy"],
            check=True,
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        stderr = e.stderr or ""
        if "DLL load failed" in stderr:
            raise SetupError(
                "A package failed to load its native DLL.\n"
                f"Install the Microsoft Visual C++ Redistributable and re-run:\n"
                f"  {VC_REDIST_URL}"
            ) from e
        raise SetupError(f"Installed packages fail to import:\n{stderr[-2000:]}") from e
    print("smoke: imports ok.")


def main() -> int:
    try:
        check_python()
        check_internet()
        ensure_venv()
        install_deps()
        ensure_model()
        smoke_test()
    except SetupError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 1
    print(
        "\nDone. Next step:\n"
        "  py main.py            # local web UI\n"
        "  py main.py photo.jpg  # CLI: writes photo.ply, photo.glb + preview\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
