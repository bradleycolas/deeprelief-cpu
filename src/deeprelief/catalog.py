"""Catalog of the supported models: role, license, official source, files.

DeepRelief itself is MIT. Every network it can drive is published by its own
team under its own license, so the terms that apply to a given run depend on
the models that run uses. This module is the single source of truth for those
terms; the installer prints them before any download.

Standard library only: the installer reads it before dependencies exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Checkpoint:
    """One official weight file, pinned by SHA-256."""

    filename: str
    url: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    role: str
    license: str
    license_url: str
    commercial_use: bool
    homepage: str
    checkpoint: Checkpoint
    outputs: tuple[str, ...]
    #: Export command, relative to the project root, run with the venv Python.
    export: tuple[str, ...] = field(default=())

    def is_installed(self, models_dir: Path) -> bool:
        return all((models_dir / name).is_file() for name in self.outputs)


_HF = "https://huggingface.co"
_APACHE = "https://www.apache.org/licenses/LICENSE-2.0"
_CC_BY_NC = "https://creativecommons.org/licenses/by-nc/4.0/"
_CC_BY_NC_SA = "https://creativecommons.org/licenses/by-nc-sa/4.0/"

MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in (
        ModelSpec(
            key="small",
            title="Depth Anything V2 Small",
            role="relative depth (default)",
            license="Apache-2.0",
            license_url=_APACHE,
            commercial_use=True,
            homepage=f"{_HF}/depth-anything/Depth-Anything-V2-Small",
            checkpoint=Checkpoint(
                "depth_anything_v2_vits.pth",
                f"{_HF}/depth-anything/Depth-Anything-V2-Small/resolve/"
                "03876f8651c73a60fe4c2c48294e09fcb6838fcf/depth_anything_v2_vits.pth",
                "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378",
                99_218_434,
            ),
            outputs=("depth_anything_v2_small.onnx", "depth_anything_v2_small.onnx.data"),
            export=("tools/export_onnx.py", "--size", "small"),
        ),
        ModelSpec(
            key="base",
            title="Depth Anything V2 Base",
            role="relative depth, finer detail",
            license="CC-BY-NC-4.0",
            license_url=_CC_BY_NC,
            commercial_use=False,
            homepage=f"{_HF}/depth-anything/Depth-Anything-V2-Base",
            checkpoint=Checkpoint(
                "depth_anything_v2_vitb.pth",
                f"{_HF}/depth-anything/Depth-Anything-V2-Base/resolve/"
                "a4e71a6c2ce52fe50df0f212066b0d4a87be9b5e/depth_anything_v2_vitb.pth",
                "0d2b7002e62d39d655571c371333340bd88f67ab95050c03591555aa05645328",
                389_961_218,
            ),
            outputs=("depth_anything_v2_base.onnx", "depth_anything_v2_base.onnx.data"),
            export=("tools/export_onnx.py", "--size", "base"),
        ),
        ModelSpec(
            key="large",
            title="Depth Anything V2 Large",
            role="relative depth, finest detail, slowest",
            license="CC-BY-NC-4.0",
            license_url=_CC_BY_NC,
            commercial_use=False,
            homepage=f"{_HF}/depth-anything/Depth-Anything-V2-Large",
            checkpoint=Checkpoint(
                "depth_anything_v2_vitl.pth",
                f"{_HF}/depth-anything/Depth-Anything-V2-Large/resolve/"
                "cbbb86a30ce19b5684b7a05155dc7e6cbc7685b9/depth_anything_v2_vitl.pth",
                "a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345",
                1_341_395_338,
            ),
            outputs=("depth_anything_v2_large.onnx", "depth_anything_v2_large.onnx.data"),
            export=("tools/export_onnx.py", "--size", "large"),
        ),
        ModelSpec(
            key="midas",
            title="MiDaS 3.1 (DPT SwinV2 Tiny)",
            role="second opinion in the ensemble",
            license="MIT",
            license_url="https://github.com/isl-org/MiDaS/blob/master/LICENSE",
            commercial_use=True,
            homepage=f"{_HF}/Intel/dpt-swinv2-tiny-256",
            checkpoint=Checkpoint(
                "midas_dpt_swinv2_tiny_256.safetensors",
                f"{_HF}/Intel/dpt-swinv2-tiny-256/resolve/"
                "f7f350e1a10a5ea58671b68ab5f49dc18ec00483/model.safetensors",
                "b11e8b50dee40e953a1c38c9d9330e3bf5512247389b87b74d0c47c263b64983",
                163_760_876,
            ),
            outputs=("midas_tiny_256.onnx",),
            export=("tools/export_midas.py",),
        ),
        ModelSpec(
            key="mobilesam",
            title="MobileSAM",
            role="object regions for the quality chain",
            license="Apache-2.0",
            license_url=_APACHE,
            commercial_use=True,
            homepage="https://github.com/ChaoningZhang/MobileSAM",
            checkpoint=Checkpoint(
                "mobile_sam.pt",
                "https://github.com/ChaoningZhang/MobileSAM/raw/"
                "f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt",
                "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f",
                40_728_226,
            ),
            outputs=("mobilesam_encoder.onnx", "mobilesam_decoder.onnx"),
            export=("tools/export_mobilesam.py",),
        ),
        ModelSpec(
            key="teed",
            title="TEED",
            role="learned contours for the quality chain",
            license="MIT",
            license_url="https://github.com/xavysp/TEED/blob/main/LICENSE",
            commercial_use=True,
            homepage="https://github.com/xavysp/TEED",
            checkpoint=Checkpoint(
                "teed_biped_5.pth",
                "https://github.com/xavysp/TEED/raw/40fa4b1391dc6424f88989d0ca75d5b592c8681d/checkpoints/BIPED/5/5_model.pth",
                "0322caf70f588355aaaf59c2bf5872b21a4b7e9f679971a7a3bb1f69b56a01ba",
                249_139,
            ),
            outputs=("teed.onnx",),
            export=("tools/export_teed.py",),
        ),
        ModelSpec(
            key="moge",
            title="MoGe-2 ViT-S",
            role="metric scale and field of view",
            license="CC-BY-NC-SA-4.0",
            license_url=_CC_BY_NC_SA,
            commercial_use=False,
            homepage=f"{_HF}/microsoft/moge-2-vits-normal",
            checkpoint=Checkpoint(
                "moge2_vits_normal.pt",
                f"{_HF}/microsoft/moge-2-vits-normal/resolve/"
                "3e105a1bb4e1b8e432f7533703854b9397fd8905/model.pt",
                "79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc",
                140_550_416,
            ),
            outputs=("moge2_vits_normal.onnx",),
            export=("tools/export_moge.py",),
        ),
    )
}

#: What each feature of the application needs, by install name.
BUNDLES: dict[str, tuple[str, ...]] = {
    "standard": ("small",),
    "ensemble": ("small", "midas"),
    "quality": ("small", "mobilesam", "teed"),
    "distance": ("small", "moge"),
    "all": tuple(MODELS),
}


def resolve(names: list[str]) -> list[ModelSpec]:
    """Expand bundle and model names into unique specs, in catalog order."""
    wanted: set[str] = set()
    for name in names:
        if name in BUNDLES:
            wanted.update(BUNDLES[name])
        elif name in MODELS:
            wanted.add(name)
        else:
            choices = ", ".join([*BUNDLES, *MODELS])
            raise ValueError(f"unknown model or bundle: {name} (choose from: {choices})")
    return [spec for key, spec in MODELS.items() if key in wanted]


def describe(spec: ModelSpec) -> str:
    """License notice shown before a download."""
    terms = "commercial use allowed" if spec.commercial_use else "NON-COMMERCIAL USE ONLY"
    return (
        f"{spec.title}: {spec.role}\n"
        f"  license: {spec.license} ({terms})\n"
        f"  terms:   {spec.license_url}\n"
        f"  source:  {spec.homepage}"
    )
