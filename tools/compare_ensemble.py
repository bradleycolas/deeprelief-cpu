"""Compare DA-V2 alone vs DA-V2 + MiDaS ensemble on a NYU subset.

Development measurement only: the official full-set (654) number for DA-V2
Small lives in ``tools/eval.py`` output. This script reads the first N images
of the same parquet files and applies the identical protocol (Eigen crop,
scale/shift alignment, macro-averaged delta1/AbsRel) to both predictors, so
the *difference* is meaningful even though absolute values on a subset are
not the official score.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from deeprelief.depth import DepthEstimator  # noqa: E402
from deeprelief.ensemble import EnsembleEstimator  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
CROP = (slice(45, 471), slice(41, 601))
MAX_DEPTH_M = 10.0
N_IMAGES = 40


def metrics(pred_disp: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Align disparity-like prediction to GT depth; return (delta1, absrel)."""
    pred = pred_disp[CROP].astype(np.float64)
    gt_c = gt[CROP].astype(np.float64)
    valid = (gt_c > 0) & (gt_c <= MAX_DEPTH_M) & np.isfinite(pred)
    if valid.sum() < 100:
        return float("nan"), float("nan")
    a = pred[valid]
    b = gt_c[valid]
    # Least squares scale/shift: pred ~= s * depth + t  -> depth = (pred - t)/s.
    design = np.stack([b, np.ones_like(b)], axis=1)
    sol, *_ = np.linalg.lstsq(design, a, rcond=None)
    s, t = float(sol[0]), float(sol[1])
    if s == 0:
        return float("nan"), float("nan")
    aligned = (a - t) / s
    aligned = np.clip(aligned, 1e-6, None)
    ratio = np.maximum(aligned / b, b / aligned)
    delta1 = float((ratio < 1.25).mean())
    absrel = float((np.abs(aligned - b) / b).mean())
    return delta1, absrel


def main() -> int:
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import eval as eval_mod  # the official eval harness (protocol + loaders)

    examples, _ = eval_mod.load_test_set(REPO_ROOT / "data" / "nyu")
    examples = examples[:N_IMAGES]
    n = len(examples)
    print(f"Comparing on first {n} images (subset, dev measurement)")

    da = DepthEstimator(REPO_ROOT / "models" / "depth_anything_v2_small.onnx")
    ens = EnsembleEstimator(da_v2_path=REPO_ROOT / "models" / "depth_anything_v2_small.onnx")

    da_d1, da_ar, en_d1, en_ar = [], [], [], []
    t0 = time.time()
    for i, (rgb_pil, depth_pil) in enumerate(examples):
        rgb = np.asarray(rgb_pil)
        gt = eval_mod.decode_depth(depth_pil)

        d1, ar = metrics(da.predict(rgb).depth, gt)
        da_d1.append(d1)
        da_ar.append(ar)

        fused = ens.predict(rgb).depth
        d1, ar = metrics(fused, gt)
        en_d1.append(d1)
        en_ar.append(ar)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{n} ({time.time() - t0:.0f}s)")

    def mean(x: list[float]) -> float:
        return float(np.nanmean(x))

    print("\n=== Subset comparison (NOT the official full-set score) ===")
    print(f"DA-V2 alone : delta1={mean(da_d1):.4f}  AbsRel={mean(da_ar):.4f}")
    print(f"Ensemble    : delta1={mean(en_d1):.4f}  AbsRel={mean(en_ar):.4f}")
    d_d1 = mean(en_d1) - mean(da_d1)
    d_ar = mean(en_ar) - mean(da_ar)
    print(f"Delta       : delta1={d_d1:+.4f}  AbsRel={d_ar:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
