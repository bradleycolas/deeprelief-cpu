"""Reproducible evaluation on the NYU Depth V2 test split.

    python tools/eval.py relative --method small
    python tools/eval.py relative --method base --limit 30
    python tools/eval.py metric --method anchored --camera known

``relative`` scores the shape of the depth map. Each prediction is aligned to
the ground truth per image with a scale and a shift, in the space the model
outputs: inverse depth for disparity models, depth for MoGe-2. This is the
standard protocol for affine-invariant models.

``metric`` scores distances in meters exactly as the application reports them.
Nothing is aligned: the ground truth is only used to compute the error.

Data: validation parquet files of the ``sayakpaul/nyu_depth_v2`` mirror
(Silberman et al., research use), to place in ``data/nyu/``:
https://huggingface.co/datasets/sayakpaul/nyu_depth_v2/tree/refs%2Fconvert%2Fparquet/default/partial-validation

Eigen center crop, valid pixels 0 < depth <= 10 m, metrics averaged over
images, 95% bootstrap confidence intervals (2000 resamples, fixed seed).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from _common import ROOT
from PIL import Image

DATA_DIR = ROOT / "data" / "nyu"
CROP = (slice(45, 471), slice(41, 601))
MAX_DEPTH_M = 10.0
#: Focal length of the NYU Depth V2 color camera, in pixels at 640x480.
NYU_FOCAL_PX = 518.857901

RELATIVE_METHODS = ("small", "base", "large", "midas", "ensemble", "quality", "moge")
METRIC_METHODS = ("moge", "anchored")


def load_examples(start: int, step: int, limit: int):
    """Yield (index, rgb uint8, depth in meters) without loading the whole split."""
    import pyarrow.parquet as pq

    files = sorted(DATA_DIR.glob("validation-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no validation-*.parquet in {DATA_DIR} (see the docstring)")
    wanted = iter(range(start, start + step * limit, step))
    target, offset = next(wanted, None), 0
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(16, columns=["image", "depth_map"]):
            while target is not None and target < offset + len(batch):
                row = batch.slice(target - offset, 1).to_pylist()[0]
                rgb = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                depth = np.asarray(Image.open(io.BytesIO(row["depth_map"]["bytes"])))
                yield target, np.asarray(rgb), depth.astype(np.float64)
                target = next(wanted, None)
            offset += len(batch)
            if target is None:
                return


def align(prediction: np.ndarray, truth: np.ndarray, inverse: bool) -> np.ndarray:
    """Least-squares scale and shift, fitted in inverse depth when ``inverse``."""
    design = np.stack([prediction, np.ones_like(prediction)], axis=1)
    coef, *_ = np.linalg.lstsq(design, 1.0 / truth if inverse else truth, rcond=None)
    fitted = np.maximum(design @ coef, 1e-6)
    return np.clip(1.0 / fitted if inverse else fitted, 1e-3, MAX_DEPTH_M)


def scores(prediction: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """(delta1, absolute relative error)."""
    ratio = np.maximum(prediction / truth, truth / prediction)
    return float(np.mean(ratio < 1.25)), float(np.mean(np.abs(prediction - truth) / truth))


def interval(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(7)
    means = values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1)
    return [round(float(v), 4) for v in np.percentile(means, [2.5, 97.5])]


def relative_predictor(method: str):
    """(function rgb -> map, whether the map is in inverse depth)."""
    from deeprelief import pipeline

    if method == "moge":
        from deeprelief.moge import MoGeEstimator

        estimator = MoGeEstimator()
        return lambda rgb: estimator.predict(rgb).depth, False
    if method == "midas":
        from deeprelief.midas import MiDaSEstimator

        midas = MiDaSEstimator()
        return lambda rgb: midas.predict(rgb).depth, True
    options = pipeline.Options(
        model=method if method in pipeline.DEPTH_MODELS else "small",
        ensemble=method == "ensemble",
        quality=method == "quality",
    )
    return lambda rgb: pipeline.relative_disparity(rgb, options), True


def metric_predictor(method: str, model: str, power: str, focal_px: float | None):
    from deeprelief import pipeline
    from deeprelief.metric import anchor_disparity
    from deeprelief.moge import POWER_TOKENS, MoGeEstimator

    estimator = MoGeEstimator()
    options = pipeline.Options(model=model)

    def predict(rgb: np.ndarray) -> np.ndarray:
        depth = estimator.predict(rgb, POWER_TOKENS[power], focal_px).depth
        if method == "moge":
            return depth
        return anchor_disparity(pipeline.relative_disparity(rgb, options), depth)

    return predict


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("task", choices=("relative", "metric"))
    parser.add_argument("--method", required=True)
    parser.add_argument("--model", default="small", help="depth model of the anchored method")
    parser.add_argument("--power", default="balanced", help="MoGe-2 effort")
    parser.add_argument(
        "--camera",
        choices=("known", "unknown"),
        default="unknown",
        help="metric: whether the focal length is given, as EXIF does",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--limit", type=int, default=30, help="number of images")
    args = parser.parse_args()
    methods = RELATIVE_METHODS if args.task == "relative" else METRIC_METHODS
    if args.method not in methods:
        parser.error(f"--method for {args.task}: {', '.join(methods)}")

    sys.path.insert(0, str(ROOT / "src"))
    inverse = None
    if args.task == "relative":
        predict, inverse = relative_predictor(args.method)
    else:
        focal = NYU_FOCAL_PX if args.camera == "known" else None
        predict = metric_predictor(args.method, args.model, args.power, focal)

    results, indices = [], []
    started = time.perf_counter()
    for index, rgb, truth in load_examples(args.start, args.step, args.limit):
        prediction, truth = predict(rgb)[CROP].astype(np.float64), truth[CROP]
        valid = (truth > 0) & (truth <= MAX_DEPTH_M) & np.isfinite(prediction)
        p, t = prediction[valid], truth[valid]
        if inverse is not None:
            p = align(p, t, inverse)
        results.append(scores(p, t))
        indices.append(index)
    delta1, absrel = np.array(results).T
    summary = {
        "task": args.task,
        "method": args.method,
        "images": len(results),
        "indices": f"{indices[0]}..{indices[-1]} step {args.step}",
        "delta1": round(float(delta1.mean()), 4),
        "delta1_ci95": interval(delta1),
        "absrel": round(float(absrel.mean()), 4),
        "absrel_ci95": interval(absrel),
        "seconds_per_image": round((time.perf_counter() - started) / len(results), 2),
    }
    if args.task == "metric":
        summary |= {"model": args.model, "power": args.power, "camera": args.camera}
        summary["absrel_median"] = round(float(np.median(absrel)), 4)
        summary["share_of_images_under_25_percent"] = round(float(np.mean(absrel < 0.25)), 3)
    print(json.dumps(summary))
    out = Path(DATA_DIR / "results.jsonl")
    with out.open("a") as f:
        f.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
