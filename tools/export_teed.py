"""Export TEED (MIT) to ONNX from its official BIPED checkpoint.

TEED's repo pulls heavy visualization dependencies (kornia, scikit-image,
scikit-learn) through its utils package, which the model itself never
uses. ``tools/teed_build/`` therefore holds the model's own source files
(ted.py + the smish activations, MIT, from xavysp/TEED) with only the
import lines adjusted, so the export needs nothing but torch.

Run once (requires the [export] extra and models/teed_biped_5.pth,
fetched by tools/download_quality_models.py):

    python tools/export_teed.py

Writes models/teed.onnx (+ external data file) and verifies ONNX/PyTorch
parity on a random input.
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tools" / "teed_build"))

from ted_standalone import TED  # noqa: E402


class FusedOnly(torch.nn.Module):
    """TEED returns 4 multi-scale outputs; inference uses the fused last one."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)[-1]


def main() -> int:
    checkpoint = ROOT / "models" / "teed_biped_5.pth"
    if not checkpoint.exists():
        print(f"ERROR: checkpoint not found: {checkpoint}", file=sys.stderr)
        print("Run tools/download_quality_models.py first.", file=sys.stderr)
        return 1
    model = TED()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    wrapped = FusedOnly(model).eval()

    dummy = torch.rand(1, 3, 352, 352)
    with torch.no_grad():
        reference = wrapped(dummy).numpy()
    out_path = ROOT / "models" / "teed.onnx"
    torch.onnx.export(
        wrapped,
        dummy,
        str(out_path),
        input_names=["image"],
        output_names=["edges"],
        dynamic_axes={"image": {0: "batch", 2: "h", 3: "w"}, "edges": {0: "batch", 2: "h", 3: "w"}},
        opset_version=18,
        dynamo=False,
    )
    import onnxruntime as ort

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    result = session.run(None, {"image": dummy.numpy()})[0]
    diff = float(np.abs(result - reference).max())
    print(f"exported {out_path} (params: {sum(p.numel() for p in model.parameters())})")
    print(f"parity max abs diff: {diff:.2e}")
    if diff > 1e-4:
        print("ERROR: parity check failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
