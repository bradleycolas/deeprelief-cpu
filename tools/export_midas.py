"""Export MiDaS 3.1 DPT SwinV2 Tiny (MIT) to ONNX and verify numeric parity.

Reads the verified safetensors file; the architecture comes from the
``transformers`` DPT implementation. Input: float32 NCHW, 256x256, normalized
to [-1, 1] as in the official image processor (see deeprelief.midas).
"""

from __future__ import annotations

import json
import sys
import urllib.request

import numpy as np
import torch
from _common import MODELS, PARITY_MAX_ABS_DIFF, ROOT

sys.path.insert(0, str(ROOT / "src"))

from deeprelief.catalog import MODELS as CATALOG  # noqa: E402

SIZE = 256


class DepthOnly(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=image).predicted_depth


def main() -> int:
    import onnxruntime as ort
    from safetensors.torch import load_file
    from transformers import DPTConfig, DPTForDepthEstimation

    checkpoint = CATALOG["midas"].checkpoint
    config_url = checkpoint.url.replace("model.safetensors", "config.json")
    with urllib.request.urlopen(config_url, timeout=60) as response:
        config = DPTConfig(**json.load(response))
    model = DPTForDepthEstimation(config)
    result = model.load_state_dict(load_file(MODELS / checkpoint.filename), strict=False)
    # Non-persistent buffers may be absent; an unknown or missing weight may not.
    parameters = {name for name, _ in model.named_parameters()}
    missing = parameters.intersection(result.missing_keys)
    if missing or result.unexpected_keys:
        print(f"ERROR: weights mismatch: {missing} {result.unexpected_keys}", file=sys.stderr)
        return 1
    wrapped = DepthOnly(model).eval()

    sample = torch.from_numpy(
        np.random.default_rng(0).uniform(-1, 1, (1, 3, SIZE, SIZE)).astype(np.float32)
    )
    out_path = MODELS / "midas_tiny_256.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapped,
            (sample,),
            str(out_path),
            input_names=["image"],
            output_names=["depth"],
            opset_version=18,
            dynamo=False,
        )
        reference = wrapped(sample).numpy()
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    exported = session.run(None, {"image": sample.numpy()})[0]
    # MiDaS outputs are in the hundreds, so parity is relative to the output range.
    gap = float(np.abs(exported - reference).max() / np.abs(reference).max())
    print(f"parity: max relative gap {gap:.2e}")
    if gap >= PARITY_MAX_ABS_DIFF:
        out_path.unlink()
        print("ERROR: parity check failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
