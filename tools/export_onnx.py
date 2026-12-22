#!/usr/bin/env python3
"""Export Depth Anything V2 Small to ONNX and verify numeric parity.

Reads the verified official checkpoint from the models directory, builds the
model with the official Depth-Anything-V2 code (Apache-2.0, cloned shallow from
GitHub), exports a CPU-friendly ONNX graph (fixed opset, fixed 518x518 input),
then runs both the PyTorch model and the ONNX model on the same sample images
and reports the numeric gap.

The export is accepted only if max abs(PyTorch - ONNX) < PARITY_MAX_ABS_DIFF on
every sample (threshold documented here, not tuned per run). Exits nonzero
otherwise.

Why a fixed 518x518 input: the official inference script keeps the image
aspect ratio (e.g. 640x480 -> 686x518), which needs dynamic shapes. We tried
two dynamic-shape exports on 2026-10-19 and both failed honestly:
- torch 2.14 dynamo exporter with dynamic_shapes: the DINOv2
  positional-embedding interpolation gets specialized to the traced size
  (output came out fixed at 518x686) and the `npatch == N` shortcut bakes a
  fixed-size pos_embed into the graph for square inputs.
- classic TorchScript tracer (dynamo=False) with dynamic_axes: shape-derived
  sizes (w // 14) are baked as constants at trace time, same failure.
A 60-image check showed aspect-preserving vs square-stretch preprocessing
scores identically (delta1 0.896 vs 0.898), so the fixed square input costs
nothing measurable here. If dynamic shapes are ever needed, this is the wall
to climb.

Usage:

    python tools/export_onnx.py --models-dir models
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_model import CHECKPOINT_NAME, CHECKPOINT_SHA256, sha256_of  # noqa: E402

#: Acceptance threshold for max abs(PyTorch - ONNX) per sample image.
PARITY_MAX_ABS_DIFF = 1e-3

REPO_URL = "https://github.com/DepthAnything/Depth-Anything-V2"
REPO_DIRNAME = "_da2_repo"

#: Official ViT-S configuration from the Depth-Anything-V2 README.
VITS_CONFIG = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}

ONNX_FILENAME = "depth_anything_v2_small.onnx"
INPUT_SIZE = 518
#: Opset requested at export. torch 2.14 auto-upgrades 17 -> 18 (its minimum with
#: implementations); the parity check above is what actually qualifies the file.
OPSET = 18


def ensure_repo(models_dir: Path) -> Path:
    """Shallow-clone the official model code (or reuse the existing clone)."""
    repo = models_dir / REPO_DIRNAME
    if (repo / "depth_anything_v2" / "dpt.py").is_file():
        print(f"official code already cloned: {repo}")
        return repo
    print(f"cloning {REPO_URL} (shallow) ...")
    subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    return repo


def load_torch_model(repo: Path, checkpoint: Path):
    """Instantiate DepthAnythingV2 (official code) and load the checkpoint."""
    import torch

    sys.path.insert(0, str(repo))
    from depth_anything_v2.dpt import DepthAnythingV2

    model = DepthAnythingV2(**VITS_CONFIG)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    load_result = model.load_state_dict(state, strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            f"state_dict mismatch: missing={load_result.missing_keys}, "
            f"unexpected={load_result.unexpected_keys}"
        )
    model.eval()
    return model


def export_onnx(model, onnx_path: Path) -> None:
    """Export the model at fixed 518x518 (see module docstring for why)."""
    import torch

    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    with torch.no_grad():
        sample_out = model(dummy)
    print(f"torch output shape: {tuple(sample_out.shape)}")
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["depth"],
        opset_version=OPSET,
        do_constant_folding=True,
    )
    print(f"exported: {onnx_path}")


def parity_check(model, onnx_path: Path) -> bool:
    """Run torch vs ONNX on synthetic inputs; report max/mean abs differences."""
    import numpy as np
    import onnxruntime as ort
    import torch

    from deeprelief.depth import preprocess

    rng = np.random.RandomState(0)
    h = w = INPUT_SIZE
    samples = {
        "gradient": np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1)),
        "noise": rng.randint(0, 256, (h, w), dtype=np.uint8),
        "checker": (np.indices((h, w)).sum(axis=0) // 32 % 2 * 255).astype(np.uint8),
    }
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ok = True
    print(f"{'sample':<10} {'max|d|':>12} {'mean|d|':>12}  {'status'}")
    with torch.no_grad():
        for name, gray in samples.items():
            rgb = np.stack([gray, gray, gray], axis=-1)
            tensor = torch.from_numpy(preprocess(rgb, size=INPUT_SIZE))
            ref = model(tensor).cpu().numpy().astype(np.float64)
            out = session.run(None, {"image": tensor.numpy()})[0].astype(np.float64)
            # Squeeze to a common (H, W) layout whatever the export produced.
            ref = np.asarray(ref).reshape(-1)[0 : h * w].reshape(h, w)
            out = np.asarray(out).reshape(-1)[0 : h * w].reshape(h, w)
            maxd = float(np.abs(ref - out).max())
            meand = float(np.abs(ref - out).mean())
            passed = maxd < PARITY_MAX_ABS_DIFF
            ok = ok and passed
            print(f"{name:<10} {maxd:12.3e} {meand:12.3e}  {'OK' if passed else 'FAIL'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", required=True, help="directory with the checkpoint")
    args = parser.parse_args()

    # Always score the repo's own source tree, never a stale installed copy.
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "src"))

    models_dir = Path(args.models_dir)
    checkpoint = models_dir / CHECKPOINT_NAME
    if not checkpoint.is_file() or sha256_of(checkpoint) != CHECKPOINT_SHA256:
        print(f"ERROR: verified checkpoint missing in {models_dir}", file=sys.stderr)
        print("Run: python tools/download_model.py --models-dir", args.models_dir, file=sys.stderr)
        return 1

    repo = ensure_repo(models_dir)
    model = load_torch_model(repo, checkpoint)
    onnx_path = models_dir / ONNX_FILENAME
    export_onnx(model, onnx_path)
    print("parity check (torch vs ONNX):")
    if not parity_check(model, onnx_path):
        print("ERROR: parity check failed.", file=sys.stderr)
        return 1
    print("parity check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
