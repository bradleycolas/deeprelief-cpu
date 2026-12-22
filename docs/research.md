# DeepRelief: research notes

All facts below were verified against the official sources listed. No figure is invented:
anything not found is marked as such. Research completed 2026-10-19.

## Direction A: Monocular depth (Depth Anything V2 / MiDaS / ZoeDepth)

### A1. Depth Anything V2 (HKU / TikTok, NeurIPS 2024)

- Code license: **Apache-2.0** (LICENSE badge on the official repo).
- Weights license: **Depth-Anything-V2-Small = Apache-2.0**;
  **Depth-Anything-V2-Base / Large / Giant = CC-BY-NC-4.0** (non-commercial).
  Source: LICENSE section of the official README :
  "Depth-Anything-V2-Small model is under the Apache-2.0 license.
  Depth-Anything-V2-Base/Large/Giant models are under the CC-BY-NC-4.0 license."
  https://github.com/DepthAnything/Depth-Anything-V2
- Trap: only the Small weights are commercially usable. Metric fine-tuned variants
  (Hypersim / VKITTI) have no separately stated license (unverified).
- CPU inference time: **not published** officially. Model sizes: Small 24.8M params,
  Base 97.5M, Large 335.3M, Giant 1.3B. The paper only claims "10x faster than SD-based models".
- Published metrics (paper arXiv 2406.09414, Table 5, zero-shot, affine-invariant relative
  depth, i.e. with standard scale/shift alignment):
  - ViT-S (release weights): NYU-Depth **δ1 = 0.928, AbsRel = 0.084**
  - ViT-B: δ1 = 0.976, AbsRel = 0.049
  - ViT-L: δ1 = 0.979, AbsRel = 0.045
  - DA-2K benchmark (pairwise accuracy): S 89.8 %, B 92.9 %, L 96.0 %
  - Table 4 (fine-tuned ON NYUv2, not the release weights): ViT-S δ1 0.973 / AbsRel 0.053.
- ONNX: **no official export**. The README lists ONNX under "Community Support" only:
  https://github.com/fabio-sim/Depth-Anything-ONNX. Officially: Apple Core ML
  (apple/coreml-depth-anything-v2-small) and Hugging Face Transformers support.
  Exportable via torch.onnx (standard DINOv2 + DPT architecture).
- Weights: `depth_anything_v2_vits.pth` = 99,218,434 bytes (~99 MB), verified via the HF API.
  Official URL: https://huggingface.co/depth-anything/Depth-Anything-V2-Small
  Metric indoor variant: https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf

### A2. MiDaS v3.1 (Intel Labs: repo archived August 2025)

- Code license: **MIT** (LICENSE file + README license section).
- Weights license: **no separate license found**; shipped in the releases of the MIT-licensed
  repo with no non-commercial statement. https://github.com/isl-org/MiDaS
- CPU inference time: the only one of the three with an official CPU figure. README
  "Speed on Camera Feed": **22 FPS on CPU** (Windows 10, Intel i7-1185G7 3.00 GHz, 16 GB RAM,
  640x480, model `openvino_midas_v21_small_256` via OpenVINO) ≈ 45 ms/image.
  GPU FPS (RTX 3090, paper): Swin2T-256: 64, LeViT-224: 73, Next-ViT-L: 30, v21_small: 90.
- Published metrics (tech report arXiv 2307.14460, Table 1). For NYU/KITTI/TUM the paper
  reports the **% of "bad" pixels** with δ1 (max(pred/gt, gt/pred) > 1.25), §4.1,
  so δ1 = 1 − err/100:
  - DPT_SwinV2_T_256 (42M): NYU err 5.553 %* → **δ1 = 0.9445** (* = NYU in its training set, not zero-shot)
  - DPT_LeViT_224 (51M): 8.642 %* → **δ1 = 0.9136**
  - DPT_Next_ViT_L_384 (72M): 3.479 %* → **δ1 = 0.9652**
  - DPT_BEiT_L_512 (345M): 1.862 %* → **δ1 = 0.9814**
  - Legacy v3.0 DPT-Large (true zero-shot): 8.318 → **δ1 = 0.9168**
  - Legacy v2.1 Small256 (21M, true zero-shot): 13.43 → **δ1 = 0.8657**
  - Equivalent AbsRel (ETH3D REL): Swin2T 0.111, LeViT 0.121, v21_small 0.134, BEiT512-L 0.066.
- ONNX: official **only for MiDaS v2.1** ("via TensorFlow or ONNX: See README in the `tf`
  subdirectory. Currently only supports MiDaS v2.1"). No official ONNX for the DPT v3.x models.
- Weights (verified via the GitHub API, release v3_1):
  - `dpt_swin2_tiny_256.pt`: 172,162,911 bytes (~172 MB) :
    https://github.com/isl-org/MiDaS/releases/download/v3_1/dpt_swin2_tiny_256.pt
  - `dpt_levit_224.pt`: 204,521,887 bytes (~205 MB)
  - `openvino_midas_v21_small_256.bin`: 33,127,892 bytes (~33 MB) + .xml (official OpenVINO build, ideal for CPU)
  - `midas_v21_small_256.pt`: release v2_1 (21M params)

### A3. ZoeDepth (Intel / KAUST: repo archived, "PROJECT NOT UNDER ACTIVE MANAGEMENT")

- Code license: **MIT**. Weights: **no separate license found** (releases of the MIT repo).
  https://github.com/isl-org/ZoeDepth
- CPU inference time: **not published**. 345M params (344M MiDaS BEiT-L + ~1M metric head,
  per the paper): too heavy for "a few seconds on an ordinary CPU".
- Published metrics (paper arXiv 2302.12288, Table 1, NYU Depth v2, direct metric depth, no alignment):
  - ZoeD-M12-N: **δ1 = 0.955, AbsRel = 0.075, RMSE = 0.270**
  - ZoeD-M12-NK: δ1 = 0.953, AbsRel = 0.077, RMSE = 0.277
  - Lightweight-backbone variants (supplement): Swin2-tiny δ1 0.899 / AbsRel 0.106 :
    but only the BEiT-L models have official release weights (`hubconf.py` refuses other
    backbones for pretrained).
- ONNX: no official export found. Available in HF Transformers (Intel/zoedepth-nyu-kitti),
  exportable via Optimum, unofficial.
- Weights (verified via the GitHub API, release v1.0):
  - `ZoeD_M12_N.pt`: 1,443,406,099 bytes (~1.44 GB) :
    https://github.com/isl-org/ZoeDepth/releases/download/v1.0/ZoeD_M12_N.pt

## Direction B: Single-image full object (TripoSR family)

- Official GitHub repo: **VAST-AI-Research/TripoSR** (weights on Hugging Face: `stabilityai/TripoSR`).
- Code AND weights license: **MIT**. README: "The model is released under the MIT license,
  which includes the source code, pretrained models, and an interactive online demo".
  HF model card (https://huggingface.co/stabilityai/TripoSR): License: MIT.
  Training data: curated Objaverse subset, CC-BY (per the model card).
- Published speed: **~0.5 s on NVIDIA A100 GPU** (README + paper). **No CPU time published.**
  The code has a CPU fallback, ~6 GB VRAM needed on GPU. Architecture (ViT encoder +
  triplane transformer + dense triplane-NeRF evaluation on a 256³ grid + marching cubes +
  rembg/U2Net) is inherently slow off-GPU: GPU-only in practice for reasonable use.
- Published 3D metrics (paper arXiv 2403.02151, Tochilkin et al.; GSO and OmniObject3D,
  ~300 manually filtered objects each, 10K sampled points, brute-force rotation + ICP alignment):
  - GSO (Tab. 2): **CD 0.111, FS@0.1 0.651, FS@0.2 0.871, FS@0.5 0.980**
  - OmniObject3D (Tab. 3): **CD 0.102, FS@0.1 0.677, FS@0.2 0.890, FS@0.5 0.986**
  - Better than all compared baselines (One-2-3-45, ZeroShape, TGS, OpenLRM).
- ONNX: **no official or reliable community export found**. The mesh extraction step
  (volumetric NeRF rendering + marching cubes via the compiled C++/CUDA `torchmcubes`
  extension, installed from git at setup) cannot be exported to ONNX: ONNX Runtime would
  only cover part of the pipeline. Incompatible with the project's "full ONNX inference" goal.
- Weights: `model.ckpt` = 1.68 GB, **PyTorch pickle checkpoint** (HF flags "Detected Pickle
  imports (3)": not safetensors; pickle executes code on load, handle with care).
  Official URL: https://huggingface.co/stabilityai/TripoSR
  (auto-download via `TSR.from_pretrained("stabilityai/TripoSR")`, or manual model.ckpt + config.yaml).
- Native output: `run.py --model-save-format` supports **obj (default) and glb**: the GLB
  required by this project is natively supported. Without `--bake-texture`: vertex-colored
  mesh (trimesh); with it: UV atlas via xatlas + 2048px PNG texture. Preprocessing: rembg
  (U2Net, internally via ONNX Runtime), re-centering on a gray background.
- Install friction (Mac/Windows): `torchmcubes` compiled from git (needs a C++/CUDA
  toolchain: MSVC on Windows), plus xatlas, moderngl, gradio, etc.
- Alternatives: SF3D (Stability AI, recommended successor on the TripoSR HF page: same GPU
  profile), OpenLRM (3DTopia, MIT: same CPU/ONNX constraints). No CPU-friendly
  LRM-like alternative found.

## Direction C: 3D face via MediaPipe Face Landmarker (478 3D points)

- Code license: **Apache License 2.0** (LICENSE file at the repo root of google-ai-edge/mediapipe).
- Model license: official Model Card "MediaPipe Face Mesh V2" (Sept 15, 2022):
  "LICENSED UNDER: Apache License, Version 2.0" :
  https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf
- Bundle `face_landmarker.task` (BlazeFace short-range + FaceMesh-V2 256×256 + 1×146×2
  blendshape model, float16, ~3.6 MB):
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- Official docs: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
- **Telemetry: verified by binary inspection** of the official PyPI wheels (libmediapipe.so):
  0.10.35 contains the protobuf descriptors `mediapipe/util/analytics/log_request.proto`,
  `mediapipe_log_extension.proto`, `mediapipe_logging_enums.proto` (+24 `LogRequest`
  occurrences); 0.10.32 contains **zero** occurrences: the logging infra is not compiled in.
  Official 0.10.35 release notes: "Remove util/analytics references from GitHub build"
  (the open-source GitHub build drops analytics, the PyPI wheel: an internal Google build: keeps it).
  Official privacy notice (PyPI `mediapipe-nightly`, Google's text): "MediaPipe Tasks APIs send
  metrics about the performance and utilization of the APIs in your app to Google…".
  Conclusion for a 100 % local/private project: **pin `mediapipe==0.10.32`**.
  Not verified: actual network exfiltration (no packet capture performed).
- CPU performance: **measured** (no official desktop-CPU figure published): clean venv,
  official GCS model, official `portrait.jpg` (1024×820), IMAGE mode, XNNPACK CPU delegate
  (Linux VM, AMD EPYC 9D25, 2 vCPU): **median 12.9 ms/image** (p90 16.4 ms, n=20), 1 face.
  Install trap observed: the manylinux wheel requires system libGLESv2/libEGL even for CPU inference.
- 3D accuracy: **no standard δ1-type metric exists for this model**. Official metric in the
  model card: **IOD MAE** (mean absolute error of the **2D** landmarks normalized by
  inter-ocular distance): 2.76 % tracking, 3.24 % reacquisition (internal dataset: 1700
  selfies, 17 regions); human annotation noise: 2.56 %. Quoted from the model card:
  "the z-coordinate is obtained from synthetic data, so for a fair comparison with human
  annotations, only 2D coordinates are employed." → the z-depth has **no real ground truth**.
- Output: **478 landmarks confirmed by execution** (468 mesh + 10 iris). z is **relative**
  depth: "z-coordinates are relative to the face center of mass and are scaled proportionally
  to the face width." Measured on portrait: z ∈ [−0.067, +0.114]. The Python
  `FaceLandmarkerResult` returns only `face_landmarks` (normalized image coords) + 52
  blendshapes + 4×4 matrices: **no metric `face_world_landmarks`** (verified in the 0.10.35
  wheel source; Hand/Pose have it, Face does not).
- Limits (official docs): **faces only**, no general scenes. Designed for selfies / front
  camera tracking; degrades past 80° yaw, 8° roll, <50 % face visible, subject too far.
  Intended use: AR entertainment; "not intended for human life-critical decisions";
  landmarks "do not provide facial recognition". No face detected = no output at all.

## Decision

**Direction A with Depth Anything V2 Small.** Rationale (criterion order):

1. CPU: 24.8M params / ~99 MB: the lightest at comparable accuracy. No official CPU time
   published (will be measured; input resolution is the lever if needed). TripoSR is
   GPU-only in practice; ZoeDepth (345M, 1.44 GB) is out on this criterion.
2. License: Apache-2.0 for code AND Small weights (commercial use OK). Documented trap:
   Base/Large/Giant = CC-BY-NC-4.0, so strictly Small. MiDaS (MIT) is equally clean.
3. Measurable accuracy: δ1 = 0.928 zero-shot on NYU Depth V2 (published, paper Table 5),
   above the 0.90 target; standard scale/shift alignment protocol for relative depth.
   Better than MiDaS v21_small true zero-shot (0.866). ZoeDepth scores 0.955 but with a
   14× heavier model and direct metric depth.
4. Visual effect: dense depth map → point cloud / relief mesh works on any photo,
   convincing for a demo.
5. ONNX: exportable (standard DINOv2 + DPT); community reference export exists;
   ONNX-vs-original output gap to be measured in numbers.

**B as V2 only** (needs GPU or a remote service). **C as V2 "face mode"** (~13 ms/image CPU,
clean Apache-2.0 license, 478 points + 52 blendshapes + pose matrix = convincing demo,
pinned at 0.10.32 to avoid telemetry): δ1-style measurement is inapplicable to it.

## Addendum: metric scale with MoGe-2 (December 2026)

Depth Anything V2 Small gives no unit. Meters come from a second network.

- MoGe-2 (Microsoft Research), `moge-2-vits-normal`, 140 MB: metric point map,
  validity mask and scale from one image, with the field of view recovered from
  the points. https://github.com/microsoft/MoGe
- Code: MIT. Weights: **CC-BY-NC-SA-4.0** according to the model cards checked on
  2026-12-22, so distances are for non-commercial use. They are a separate,
  optional install for that reason.
- MiDaS was kept as an optional fusion partner, not as a default: see
  [evaluation.md](evaluation.md).
