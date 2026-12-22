"""Honest evaluation of the DeepRelief depth model on NYU Depth V2.

Protocol (fixed before measuring, 2026-10-19):
  - Data: the official 654-image NYU Depth V2 test split, via the
    ``sayakpaul/nyu_depth_v2`` Hugging Face mirror (``validation`` split),
    downloaded once as parquet to ``data/nyu/`` and read from there.
    Underlying data: NYU Depth V2 (Silberman et al.); research use.
  - Per image: raw model output (disparity-like, larger = nearer) is aligned
    to the ground-truth depth by least-squares scale/shift fit over valid
    pixels, exactly as the Depth Anything V2 paper does for affine-invariant
    models. The fitted scale sign is reported (negative = disparity-like).
  - Eigen center crop rows [45:471], cols [41:601]; valid pixels are
    0 < gt <= 10 m (NYU indoor range).
  - Metrics: delta1 = mean(max(a/gt, gt/a) < 1.25), AbsRel = mean(|a-gt|/gt),
    averaged over images (macro average, the standard).
  - Uncertainty: 95% bootstrap confidence intervals (2000 resamples over
    images), fixed seed.
  - Discipline: the test split is read once per model version. Results are
    written to ``data/nyu/results-<model>-<datarev>.json``; re-running without
    ``--force`` refuses to overwrite, so nobody can tune against the test set
    and re-report.

Published reference (Depth Anything V2 paper, arXiv 2406.09414, Table 5,
zero-shot NYU Depth V2, Small model): delta1 = 0.928, AbsRel = 0.084.
Their exact crop/resize may differ slightly; the comparison is indicative.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "nyu"
MIRROR_ID = "sayakpaul/nyu_depth_v2"
SPLIT = "validation"
N_EXPECTED = 654
MAX_DEPTH_M = 10.0
# Eigen center crop on 480x640.
CROP = (slice(45, 471), slice(41, 601))
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 7
PUBLISHED = {"delta1": 0.928, "absrel": 0.084, "source": "arXiv 2406.09414, Table 5"}


def file_hash16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_test_set(data_dir: Path) -> tuple[list, str]:
    """Load the 654 NYU test pairs from local parquet files.

    Returns (examples, data_revision) where each example is (rgb_pil, depth_pil)
    and data_revision is a hash of the parquet files, binding the results to
    the exact bytes that were scored.
    """
    import pyarrow.parquet as pq
    from PIL import Image

    files = sorted(data_dir.glob("validation-*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no validation-*.parquet in {data_dir}; download them from "
            "https://huggingface.co/api/datasets/sayakpaul/nyu_depth_v2/parquet "
            "(see README)"
        )
    h = hashlib.sha256()
    examples = []
    for f in files:
        h.update(f.name.encode())
        h.update(str(f.stat().st_size).encode())
        table = pq.read_table(f, columns=["image", "depth_map"])
        for row in table.to_pylist():
            rgb = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            depth = Image.open(io.BytesIO(row["depth_map"]["bytes"]))
            examples.append((rgb, depth))
    return examples, h.hexdigest()[:16]


def decode_depth(pil_image: object) -> np.ndarray:
    """Decode a GT depth image to meters, adapting to the stored encoding."""
    arr = np.asarray(pil_image)
    if arr.dtype == np.uint16:
        depth = arr.astype(np.float64) / 1000.0  # millimeters -> meters
    elif arr.dtype == np.uint8:
        depth = arr.astype(np.float64)
    else:
        depth = arr.astype(np.float64)
    med = float(np.median(depth[depth > 0])) if (depth > 0).any() else 0.0
    if not (0.1 < med < 20.0):
        raise ValueError(
            f"decoded depth has implausible median {med:.3f} m "
            f"(dtype {arr.dtype}, max {depth.max():.3f}); refusing to guess the unit"
        )
    return depth


def align_scale_shift(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Least-squares fit of s*pred + t to gt (both 1-D over valid pixels)."""
    a = np.stack([pred, np.ones_like(pred)], axis=1)
    (s, t), *_ = np.linalg.lstsq(a, gt, rcond=None)
    return float(s), float(t)


def per_image_metrics(aligned: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    ratio = np.maximum(aligned / gt, gt / aligned)
    delta1 = float(np.mean(ratio < 1.25))
    absrel = float(np.mean(np.abs(aligned - gt) / gt))
    return delta1, absrel


def bootstrap_ci(values: np.ndarray, reps: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(reps)
    for i in range(reps):
        means[i] = values[rng.integers(0, n, n)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate DeepRelief on NYU Depth V2.")
    ap.add_argument(
        "--limit", type=int, default=0, help="evaluate only the first N images (smoke test)"
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing results for this model+data revision",
    )
    ap.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    args = ap.parse_args()

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from deeprelief.depth import MODEL_FILENAME, DepthEstimator

    model_path = Path(args.models_dir) / MODEL_FILENAME
    if not model_path.is_file():
        print(f"model not found: {model_path}", file=sys.stderr)
        return 2

    print("loading NYU test split from data/nyu/validation-*.parquet ...")
    examples, data_rev = load_test_set(DATA_DIR)
    if len(examples) != N_EXPECTED:
        print(f"WARNING: expected {N_EXPECTED} test images, got {len(examples)}", file=sys.stderr)

    n = args.limit or len(examples)
    out_path = DATA_DIR / f"results-{model_path.stem}-{data_rev}.json"
    if out_path.exists() and not args.force:
        print(
            f"results already exist: {out_path}\nrefusing to re-read the test set (use --force)",
            file=sys.stderr,
        )
        return 3
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    estimator = DepthEstimator(model_path)
    delta1s, absrels, scales = [], [], []
    t0 = time.perf_counter()
    for i in range(n):
        rgb_pil, depth_pil = examples[i]
        rgb = np.asarray(rgb_pil)
        gt = decode_depth(depth_pil)[CROP]
        pred = estimator.predict(rgb).depth[CROP]
        valid = (gt > 0) & (gt <= MAX_DEPTH_M) & np.isfinite(pred)
        if valid.sum() < 100:
            print(f"image {i}: too few valid pixels, skipped", file=sys.stderr)
            continue
        s, t = align_scale_shift(pred[valid].ravel(), gt[valid].ravel())
        aligned = s * pred[valid].ravel() + t
        aligned = np.maximum(aligned, 1e-6)
        d1, ar = per_image_metrics(aligned, gt[valid].ravel())
        delta1s.append(d1)
        absrels.append(ar)
        scales.append(s)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n} ... {time.perf_counter() - t0:.0f}s elapsed", flush=True)

    delta1s = np.array(delta1s)
    absrels = np.array(absrels)
    scales = np.array(scales)
    d1_lo, d1_hi = bootstrap_ci(delta1s, BOOTSTRAP_REPS, BOOTSTRAP_SEED)
    ar_lo, ar_hi = bootstrap_ci(absrels, BOOTSTRAP_REPS, BOOTSTRAP_SEED)

    results = {
        "protocol": (
            "NYU Depth V2 official 654-image test split "
            "(HF mirror sayakpaul/nyu_depth_v2, validation); raw model output "
            "aligned per image by least-squares scale/shift; Eigen center crop; "
            "valid pixels 0 < gt <= 10 m; macro-averaged metrics; "
            "95% bootstrap CI (2000 reps, seed 7)."
        ),
        "n_images": int(len(delta1s)),
        "data_revision": data_rev,
        "model": MODEL_FILENAME,
        "model_sha256_16": file_hash16(model_path),
        "delta1": float(delta1s.mean()),
        "delta1_ci95": [d1_lo, d1_hi],
        "absrel": float(absrels.mean()),
        "absrel_ci95": [ar_lo, ar_hi],
        "median_fit_scale": float(np.median(scales)),
        "frac_negative_scale": float(np.mean(scales < 0)),
        "target_delta1": 0.90,
        "target_met": bool(delta1s.mean() >= 0.90),
        "published_reference": PUBLISHED,
        "seconds_total": round(time.perf_counter() - t0, 1),
    }
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
