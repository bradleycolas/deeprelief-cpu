"""Learned edge detection for DeepRelief (TEED, MIT).

TEED (Soria et al., ICCV-W 2023; xavysp/TEED, MIT) is a 59K-parameter
edge detector trained on BIPED. We exported its BIPED checkpoint to ONNX
ourselves (``tools/export_teed.py``); parity vs PyTorch is 2.8e-07.
The edge probability map is used as a barrier for depth refinement:
smoothing must not bleed across a probable object contour.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort

#: BGR channel means of the BIPED training set (HED-style preprocessing).
_BGR_MEAN = np.array([104.007, 116.669, 122.679], dtype=np.float32)


class EdgeDetector:
    """TEED edge probability via ONNX Runtime (CPU)."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        if model_path:
            path = Path(model_path)
        else:
            path = Path(__file__).parent.parent.parent / "models" / "teed.onnx"
        if not path.exists():
            raise FileNotFoundError(f"TEED model not found: {path}")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """RGB uint8 (H, W, 3) -> edge probability float32 (H, W) in [0, 1]."""
        bgr = rgb[..., ::-1].astype(np.float32)
        inp = (bgr - _BGR_MEAN).transpose(2, 0, 1)[None, ...]
        logits = self.session.run(None, {"image": inp})[0][0, 0]
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def edge_barrier(edge_prob: np.ndarray, low: float = 0.62, high: float = 0.92) -> np.ndarray:
    """Map edge probabilities to a barrier strength in [0, 1].

    Weak responses (texture speckle) fall below ``low`` and are ignored;
    confident contours saturate at 1. The barrier is dilated by one pixel
    so a depth step sitting beside the detected contour is also protected.
    """
    barrier = np.clip((edge_prob - low) / (high - low), 0.0, 1.0)
    padded = np.pad(barrier, 1, mode="edge")
    dilated = np.maximum.reduce(
        [
            padded[:-2, :-2],
            padded[:-2, 1:-1],
            padded[:-2, 2:],
            padded[1:-1, :-2],
            padded[1:-1, 1:-1],
            padded[1:-1, 2:],
            padded[2:, :-2],
            padded[2:, 1:-1],
            padded[2:, 2:],
        ]
    )
    return dilated.astype(np.float32)
