#!/usr/bin/env python3
"""Download the official Depth Anything V2 Small checkpoint and verify SHA-256.

Standard library only, so MacConfig.py / WindowsConfig.py can call it with the
system Python before any dependency is installed.

Tries each URL in CHECKPOINT_URLS in order (official source first, fallback
mirror second). Any hash mismatch deletes the file and moves to the next URL.
Exits nonzero unless a verified checkpoint exists afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Official Depth Anything V2 Small checkpoint (PyTorch).
# Code: Apache-2.0. Weights (Small): Apache-2.0 — see docs/research.md.
# Size verified via the Hugging Face API: 99,218,434 bytes.
CHECKPOINT_NAME = "depth_anything_v2_vits.pth"
CHECKPOINT_URLS = [
    "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth",
    # Fallback mirror (second official host): TBD, added once verified, never invented.
]
# SHA-256 of the official file, verified 2026-10-19 after downloading from the
# official Hugging Face URL (99,218,434 bytes, matches the size published via the HF API).
CHECKPOINT_SHA256 = "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", required=True, help="directory for the checkpoint")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / CHECKPOINT_NAME

    if dest.exists() and sha256_of(dest) == CHECKPOINT_SHA256:
        print(f"checkpoint already verified: {dest}")
        return 0
    if dest.exists():
        print("checkpoint hash mismatch, re-downloading ...")
        dest.unlink()

    for url in CHECKPOINT_URLS:
        print(f"downloading {CHECKPOINT_NAME} from {url} ...")
        try:
            with urllib.request.urlopen(url, timeout=120) as response, dest.open("wb") as f:
                shutil.copyfileobj(response, f, length=1 << 20)
        except (urllib.error.URLError, OSError) as e:
            print(f"failed: {e}")
            continue
        if sha256_of(dest) == CHECKPOINT_SHA256:
            print(f"verified (SHA-256): {dest}")
            return 0
        print("hash mismatch, trying next URL ...")
        dest.unlink(missing_ok=True)

    print("ERROR: no URL produced a verified checkpoint.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
