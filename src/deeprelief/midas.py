"""MiDaS depth estimator (Intel dpt-swinv2-tiny-256, MIT license).

This is the second model in the DeepRelief ensemble, complementing
Depth Anything V2 Small. The SwinV2 backbone gives architecturally
decorrelated errors vs DA-V2's DINOv2 backbone.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

#: MiDaS tiny input size (fixed)
MIDAS_INPUT_SIZE = 256


@dataclass(frozen=True)
class MiDaSResult:
    """Relative depth map from MiDaS."""

    depth: np.ndarray  # float32, shape (H, W), larger = nearer


class MiDaSEstimator:
    """MiDaS dpt-swinv2-tiny-256 via ONNX Runtime (CPU)."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        if model_path:
            path = Path(model_path)
        else:
            path = Path(__file__).parent.parent.parent / "models" / "midas_tiny_256.onnx"
        if not path.exists():
            raise FileNotFoundError(f"MiDaS ONNX model not found: {path}")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, rgb: np.ndarray) -> MiDaSResult:
        """RGB uint8 (H, W, 3) -> relative depth map (H, W).

        MiDaS outputs disparity-like values (larger = nearer), same
        convention as DA-V2.
        """
        h, w = rgb.shape[:2]
        # Resize to 256x256, normalize to [0, 1]
        img = Image.fromarray(rgb).resize((MIDAS_INPUT_SIZE, MIDAS_INPUT_SIZE), Image.BILINEAR)
        arr = np.asarray(img).astype(np.float32) / 255.0
        # HWC -> CHW, add batch dim
        inp = arr.transpose(2, 0, 1)[None, ...].astype(np.float32)

        out = self.session.run(None, {self.input_name: inp})[0]
        depth = out[0]  # (256, 256)

        # Upsample back to (H, W)
        depth_img = Image.fromarray(depth.astype(np.float32), mode="F")
        depth_up = np.asarray(depth_img.resize((w, h), Image.BILINEAR), dtype=np.float32)

        return MiDaSResult(depth=depth_up)
