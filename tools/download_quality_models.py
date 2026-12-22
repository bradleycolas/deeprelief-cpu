"""Download the quality-mode model sources and build their ONNX files.

Quality mode (see deeprelief.refine.quality_refine) uses two extra models,
both permissively licensed:

- MobileSAM (Apache-2.0): object masks for region consolidation.
  Checkpoint ``mobile_sam.pt`` from the official GitHub repo, plus the repo
  itself (zipped) because the ONNX export reuses its model code.
- TEED (MIT): learned edges for the refinement barrier.
  Checkpoint ``5_model.pth`` (BIPED) from the official GitHub repo.

Downloads are SHA-256 verified (stdlib only). The ONNX exports need the
[export] extra (torch, timm); when torch is importable this script runs
them, otherwise it prints the two commands to run inside the venv.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODELS = ROOT / "models"

ASSETS = [
    (
        "mobile_sam.pt",
        "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt",
        "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f",
    ),
    (
        "teed_biped_5.pth",
        "https://github.com/xavysp/TEED/raw/master/checkpoints/BIPED/5/5_model.pth",
        "0322caf70f588355aaaf59c2bf5872b21a4b7e9f679971a7a3bb1f69b56a01ba",
    ),
]
MOBILESAM_ZIP_URL = "https://codeload.github.com/ChaoningZhang/MobileSAM/zip/refs/heads/master"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_verified(name: str, url: str, sha256: str) -> bool:
    dest = MODELS / name
    if dest.exists() and sha256_of(dest) == sha256:
        print(f"already verified: {dest}")
        return True
    print(f"downloading {name} from {url} ...")
    try:
        with urllib.request.urlopen(url, timeout=180) as response, dest.open("wb") as f:
            shutil.copyfileobj(response, f, length=1 << 20)
    except OSError as e:
        print(f"ERROR: download failed: {e}", file=sys.stderr)
        return False
    if sha256_of(dest) != sha256:
        print(f"ERROR: SHA-256 mismatch for {name}, deleting.", file=sys.stderr)
        dest.unlink(missing_ok=True)
        return False
    print(f"verified (SHA-256): {dest}")
    return True


def fetch_mobilesam_repo() -> bool:
    dest = MODELS / "_mobilesam_repo"
    if (dest / "mobile_sam").is_dir():
        print(f"already present: {dest}")
        return True
    print(f"downloading MobileSAM repo zip from {MOBILESAM_ZIP_URL} ...")
    try:
        with urllib.request.urlopen(MOBILESAM_ZIP_URL, timeout=180) as response:
            payload = response.read()
    except OSError as e:
        print(f"ERROR: download failed: {e}", file=sys.stderr)
        return False
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(MODELS / "_mobilesam_zip")
    extracted = MODELS / "_mobilesam_zip" / "MobileSAM-master"
    extracted.rename(dest)
    shutil.rmtree(MODELS / "_mobilesam_zip")
    print(f"extracted: {dest}")
    return True


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    ok = all(fetch_verified(name, url, sha) for name, url, sha in ASSETS)
    ok = fetch_mobilesam_repo() and ok
    if not ok:
        return 1

    outputs = [
        MODELS / "mobilesam_encoder.onnx",
        MODELS / "mobilesam_decoder.onnx",
        MODELS / "teed.onnx",
    ]
    if all(p.exists() for p in outputs):
        print("quality ONNX models already built.")
        return 0
    try:
        import timm  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        print(
            "Downloads OK. To build the ONNX files, install the export extra\n"
            "and run:\n"
            '  pip install -e ".[export]"\n'
            "  python tools/export_mobilesam.py\n"
            "  python tools/export_teed.py"
        )
        return 0
    for script in ("export_mobilesam.py", "export_teed.py"):
        print(f"running tools/{script} ...")
        if subprocess.run([sys.executable, str(ROOT / "tools" / script)]).returncode != 0:
            print(f"ERROR: {script} failed", file=sys.stderr)
            return 1
    print("quality models ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
