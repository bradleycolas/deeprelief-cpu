"""Helpers shared by the model tools. Standard library only."""

from __future__ import annotations

import hashlib
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

#: Maximum absolute gap accepted between a PyTorch model and its ONNX export.
PARITY_MAX_ABS_DIFF = 1e-3


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(url: str, dest: Path, sha256: str) -> None:
    """Download to a temporary name; the final file only ever holds verified bytes."""
    if dest.is_file() and sha256_of(dest) == sha256:
        print(f"already verified: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    print(f"downloading {dest.name} ...", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as f:
            shutil.copyfileobj(response, f, length=1 << 20)
        found = sha256_of(partial)
        if found != sha256:
            raise RuntimeError(f"SHA-256 mismatch for {dest.name}: {found}")
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    print(f"verified (SHA-256): {dest.name}")


def fetch_source(repo: str, commit: str, dest: Path) -> Path:
    """Fetch the official model code at a pinned commit (needed for export only)."""
    marker = dest / ".deeprelief-commit"
    if marker.is_file() and marker.read_text().strip() == commit:
        return dest
    print(f"fetching {repo} at {commit[:12]} ...", flush=True)
    url = f"https://codeload.github.com/{repo}/zip/{commit}"
    with urllib.request.urlopen(url, timeout=180) as response:
        payload = response.read()
    staging = dest.with_name(dest.name + ".part")
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(staging)
    (extracted,) = staging.iterdir()
    shutil.rmtree(dest, ignore_errors=True)
    extracted.rename(dest)
    staging.rmdir()
    marker.write_text(commit)
    return dest
