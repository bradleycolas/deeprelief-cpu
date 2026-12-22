"""Export MobileSAM (Apache-2.0) to split ONNX: encoder + decoder.

MobileSAM's official export script only produces the prompt decoder (it
takes precomputed image embeddings). A pure ONNX Runtime pipeline needs
the image encoder as its own graph too, so we export both here.

Run once during development (requires torch + timm + the MobileSAM repo
checkout and checkpoint under models/, none of which ship):

    python tools/export_mobilesam.py

Outputs models/mobilesam_encoder.onnx and models/mobilesam_decoder.onnx.
The checkpoint is ``weights/mobile_sam.pt`` from
https://github.com/ChaoningZhang/MobileSAM (Apache-2.0).
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "models" / "_mobilesam_repo"))
sys.path.insert(0, str(ROOT / "models" / "_mobilesam_repo" / "scripts"))

from export_onnx_model import SamOnnxModel  # noqa: E402
from mobile_sam import sam_model_registry  # noqa: E402


class EncoderOnly(torch.nn.Module):
    def __init__(self, sam: torch.nn.Module) -> None:
        super().__init__()
        self.encoder = sam.image_encoder

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.encoder(image)


def main() -> None:
    sam = sam_model_registry["vit_t"](checkpoint=str(ROOT / "models" / "mobile_sam.pt"))
    sam.eval()

    # Encoder: fixed 1024x1024 input (SAM canonical size), embeddings out.
    encoder = EncoderOnly(sam).eval()
    dummy_image = torch.randn(1, 3, 1024, 1024)
    with torch.no_grad():
        emb = encoder(dummy_image)
    print(f"encoder output: {tuple(emb.shape)}")
    torch.onnx.export(
        encoder,
        dummy_image,
        str(ROOT / "models" / "mobilesam_encoder.onnx"),
        input_names=["image"],
        output_names=["image_embeddings"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )
    print("encoder exported")

    # Decoder: the repo's SamOnnxModel wrapper (single-mask mode),
    # traced with batch 4 + dynamic batch axis so prompts can be batched.
    decoder = SamOnnxModel(model=sam, return_single_mask=True, use_stability_score=False)
    decoder.eval()
    embed_dim = sam.prompt_encoder.embed_dim
    embed_size = sam.prompt_encoder.image_embedding_size
    mask_input_size = [4 * x for x in embed_size]
    batch = 1
    dummy_inputs = {
        "image_embeddings": torch.randn(batch, embed_dim, *embed_size),
        "point_coords": torch.randint(low=0, high=1024, size=(batch, 1, 2), dtype=torch.float),
        "point_labels": torch.ones(batch, 1, dtype=torch.float),
        "mask_input": torch.randn(batch, 1, *mask_input_size),
        "has_mask_input": torch.zeros(batch, dtype=torch.float),
        "orig_im_size": torch.tensor([768.0, 768.0]),
    }
    torch.onnx.export(
        decoder,
        tuple(dummy_inputs.values()),
        str(ROOT / "models" / "mobilesam_decoder.onnx"),
        input_names=list(dummy_inputs.keys()),
        output_names=["masks", "iou_predictions", "low_res_masks"],
        dynamic_axes={
            "point_coords": {1: "num_points"},
            "point_labels": {1: "num_points"},
        },
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )
    print("decoder exported")


if __name__ == "__main__":
    main()
