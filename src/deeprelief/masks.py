"""Object masks for DeepRelief (MobileSAM, Apache-2.0).

MobileSAM (ChaoningZhang/MobileSAM, Apache-2.0) is a distilled Segment
Anything model: 9.7M parameters producing near-SAM-quality object masks.
We exported its encoder and prompt decoder to ONNX ourselves
(``tools/export_mobilesam.py``) and run a lean automatic-mask-generation
loop here: the encoder runs once, a 16x16 grid of point prompts is decoded
in small batches, masks are filtered by predicted IoU and deduplicated
by mask NMS, then painted into a label map (small regions on top). The
label map guides per-region depth consolidation (see deeprelief.refine).

Unlike class-based segmentation, the masks cover essentially the whole
image, so no pixel is left unassigned by construction.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

_SAM_SIZE = 1024
_PIXEL_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_PIXEL_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


@dataclass(frozen=True)
class MaskResult:
    """Painted label map from automatic mask generation."""

    labels: np.ndarray  # int32 (H, W): region id, 0 = leftover background
    num_regions: int


def _preprocess(rgb: np.ndarray) -> np.ndarray:
    """SAM preprocessing: long side to 1024, normalize, pad to square."""
    h, w = rgb.shape[:2]
    scale = _SAM_SIZE / max(h, w)
    new_h, new_w = round(h * scale), round(w * scale)
    img = Image.fromarray(rgb).resize((new_w, new_h), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    arr = (arr - _PIXEL_MEAN) / _PIXEL_STD
    out = np.zeros((_SAM_SIZE, _SAM_SIZE, 3), dtype=np.float32)
    out[:new_h, :new_w] = arr
    return out.transpose(2, 0, 1)[None, ...]


class MaskGenerator:
    """MobileSAM automatic masks via ONNX Runtime (CPU)."""

    def __init__(
        self,
        encoder_path: str | Path | None = None,
        decoder_path: str | Path | None = None,
    ) -> None:
        models = Path(__file__).parent.parent.parent / "models"
        enc = Path(encoder_path) if encoder_path else models / "mobilesam_encoder.onnx"
        dec = Path(decoder_path) if decoder_path else models / "mobilesam_decoder.onnx"
        for p in (enc, dec):
            if not p.exists():
                raise FileNotFoundError(f"MobileSAM model not found: {p}")
        self.encoder = ort.InferenceSession(str(enc), providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(str(dec), providers=["CPUExecutionProvider"])

    def _decode_points(
        self, embeddings: np.ndarray, points: np.ndarray, orig_hw: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode single-point prompts (the exported decoder is batch 1).

        points: (N, 2) float32 in original-image (x, y) coordinates.
        Returns (masks (N, H, W) bool, iou (N,) float32).
        """
        h, w = orig_hw
        masks = np.empty((points.shape[0], h, w), dtype=bool)
        ious = np.empty(points.shape[0], dtype=np.float32)
        base = {
            "image_embeddings": embeddings,
            "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
            "has_mask_input": np.zeros(1, dtype=np.float32),
            "orig_im_size": np.array([float(h), float(w)], dtype=np.float32),
        }
        for i, (x, y) in enumerate(points):
            feeds = {
                **base,
                "point_coords": np.array([[[x, y]]], dtype=np.float32),
                "point_labels": np.ones((1, 1), dtype=np.float32),
            }
            m, iou, _ = self.decoder.run(None, feeds)
            masks[i] = m[0, 0] > 0.0
            ious[i] = iou[0, 0]
        return masks, ious

    def predict(
        self,
        rgb: np.ndarray,
        grid: int = 16,
        iou_threshold: float = 0.80,
        batch: int = 16,
    ) -> MaskResult:
        """RGB uint8 (H, W, 3) -> painted label map of object regions."""
        h, w = rgb.shape[:2]
        embeddings = self.encoder.run(None, {"image": _preprocess(rgb)})[0]

        xs = (np.arange(grid) + 0.5) * (w / grid)
        ys = (np.arange(grid) + 0.5) * (h / grid)
        gx, gy = np.meshgrid(xs, ys)
        points = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)

        all_masks: list[np.ndarray] = []
        all_ious: list[np.ndarray] = []
        for start in range(0, points.shape[0], batch):
            masks, iou = self._decode_points(embeddings, points[start : start + batch], (h, w))
            all_masks.append(masks)
            all_ious.append(iou)
        masks = np.concatenate(all_masks)
        ious = np.concatenate(all_ious)

        keep = ious >= iou_threshold
        masks, ious = masks[keep], ious[keep]
        areas = masks.sum(axis=(1, 2))
        valid = (areas >= 100) & (areas <= 0.92 * h * w)
        masks, ious, areas = masks[valid], ious[valid], areas[valid]

        # Mask NMS: process by descending predicted IoU; suppress a mask
        # when it overlaps an already-kept one by IoU > 0.7.
        order = np.argsort(-ious)
        kept: list[int] = []
        for idx in order:
            suppressed = False
            for other in kept:
                inter = np.logical_and(masks[idx], masks[other]).sum()
                union = areas[idx] + areas[other] - inter
                if union > 0 and inter / union > 0.7:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(int(idx))

        # Paint: largest first, so smaller (nested) regions end up on top.
        labels = np.zeros((h, w), dtype=np.int32)
        region = 0
        for idx in sorted(kept, key=lambda i: -areas[i]):
            region += 1
            labels[masks[idx]] = region
        return MaskResult(labels=labels, num_regions=region)
