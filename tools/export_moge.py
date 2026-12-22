"""Export MoGe-2 ViT-S to ONNX from the official weights and verify parity.

Follows docs/onnx.md of the official repository: dynamic image size and a
variable token count. The graph is the raw forward pass; focal and shift
recovery live in deeprelief.moge.

Weights: CC-BY-NC-SA-4.0 (non-commercial). Code: MIT.
"""

from __future__ import annotations

import os
import sys
import types

import numpy as np
import torch
from _common import MODELS, PARITY_MAX_ABS_DIFF, ROOT, fetch_source

sys.path.insert(0, str(ROOT / "src"))

from deeprelief.catalog import MODELS as CATALOG  # noqa: E402

REPO = "microsoft/MoGe"
COMMIT = "7ff472ddecc2f05fa2efc5396337b3e0de5f7247"
OUTPUTS = ["points", "normal", "mask", "metric_scale"]


def main() -> int:
    import onnxruntime as ort

    os.environ["XFORMERS_DISABLED"] = "1"
    source = fetch_source(REPO, COMMIT, MODELS / "_moge_repo")
    sys.path.insert(0, str(source))
    # Imported at module level by the official code but only used by infer(),
    # which the export never calls.
    sys.modules.setdefault("utils3d_moge", types.ModuleType("utils3d_moge"))
    from moge.model.v2 import MoGeModel

    spec = CATALOG["moge"]
    model = MoGeModel.from_pretrained(str(MODELS / spec.checkpoint.filename)).eval()
    model.onnx_compatible_mode = True

    out_path = MODELS / spec.outputs[0]
    with torch.no_grad():
        torch.onnx.export(
            model,
            (torch.rand(1, 3, 518, 518), torch.tensor(1800)),
            str(out_path),
            input_names=["image", "num_tokens"],
            output_names=OUTPUTS,
            dynamic_axes={
                "image": {0: "batch", 2: "height", 3: "width"},
                "points": {0: "batch", 1: "height", 2: "width"},
                "normal": {0: "batch", 1: "height", 2: "width"},
                "mask": {0: "batch", 1: "height", 2: "width"},
                "metric_scale": {0: "batch"},
            },
            opset_version=18,
            dynamo=False,
        )

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    # Shapes and token counts that differ from the traced ones, on purpose.
    for (h, w), tokens in (((518, 518), 1800), ((480, 640), 1200), ((768, 576), 2400)):
        yy, xx = np.mgrid[0:h, 0:w]
        ramp = np.stack([xx / w, yy / h, (xx + yy) / (h + w)]).astype(np.float32)
        image = np.clip(ramp + rng.normal(0, 0.05, ramp.shape), 0, 1).astype(np.float32)[None]
        with torch.no_grad():
            reference = model(torch.from_numpy(image), torch.tensor(tokens))
        exported = session.run(
            None, {"image": image, "num_tokens": np.array(tokens, dtype=np.int64)}
        )
        for name, value in zip(OUTPUTS, exported, strict=True):
            ref = reference[name].numpy()
            gap = float(np.abs(value - ref).max() / max(1.0, np.abs(ref).max()))
            worst = max(worst, gap)
            print(f"{h}x{w} tokens={tokens} {name:<13} gap {gap:.2e}")
    if worst >= PARITY_MAX_ABS_DIFF:
        out_path.unlink()
        print("ERROR: parity check failed.", file=sys.stderr)
        return 1
    print("parity check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
