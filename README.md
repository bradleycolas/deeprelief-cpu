<p align="center">
  <img src="assets/deeprelief-logo.svg" alt="DeepRelief" width="420">
</p>

# DeepRelief CPU

**One image, meters, a 3D model. Entirely local.**

DeepRelief CPU is a 3D vision architecture that turns a single image
into a depth map, distances in meters, and a 3D model, with no cloud,
no GPU, and no LiDAR. Everything runs on the processor of an ordinary
computer, including machines with limited resources.

This is the CPU edition. A GPU edition, with a more advanced
architecture and higher precision, will live in its own repository.

Français : [docs/description.md](docs/description.md) ·
English: [docs/description-en.md](docs/description-en.md)

## What it does

- **Depth map.** A black-and-white depth map with reinforced local
  contrast, and a color heat map of depth where each color is a
  distance, with its legend.
- **Distances in meters.** MoGe-2, made usable on CPU (see below),
  estimates metric distances and the camera field of view from the
  image alone. These are estimates, typically within ±10-25%, not
  tape-measure values.
- **3D model.** The depth map is back-projected into a colored point
  cloud and a discontinuity-aware relief mesh (quads crossing a depth
  edge are dropped, so foreground/background "webs" never appear),
  exported as standard `.ply` and `.glb` files, with an interactive
  Three.js viewer in a local web page.
- **Effects.** Portrait blur, depth fog, tilt-shift, and a parallax
  GIF, all driven by the estimated depth, in pure numpy/PIL.

## Install

```bash
# macOS
python3 MacConfig.py
# Windows
py WindowsConfig.py
```

The config scripts use the standard library only: they create `.venv`,
install the pinned dependencies, download and SHA-256-verify the
official checkpoint, export the ONNX model, and print the next
command. Re-running is safe: finished steps are skipped. Model
weights are never committed to this repository; they live in
`models/` and are downloaded from the official source.

Requires Python 3.10+. No internet after install.

## Use

```bash
python main.py              # local web UI -> http://127.0.0.1:8765
python main.py photo.jpg    # CLI: writes photo.ply, photo.glb, preview PNG
```

CLI options (with a photo):

```bash
python main.py photo.jpg --ensemble   # DA-V2 + MiDaS ensemble (better depth)
python main.py photo.jpg --tta        # test-time augmentation (flip averaging)
python main.py photo.jpg --quality    # full quality chain (slow, sharpest)
python main.py photo.jpg --portrait   # also write photo_portrait.png
python main.py photo.jpg --fog        # also write photo_fog.png
python main.py photo.jpg --parallax   # also write photo_3d.gif
python main.py photo.jpg --color      # also write the color depth map
```

## How it works

DeepRelief trains no model. The networks (Depth Anything V2, MoGe-2,
MiDaS, MobileSAM, TEED) are bricks published by their respective
teams. Our work is the system built around them:

- **Tiled ONNX inference on CPU**, with scale reconciliation between
  tiles, so models designed for GPU run on an ordinary laptop.
  Measured peaks on a small 2-core virtual machine: 0.6 GB of RAM
  and ~9 s per photo in standard mode; 1.4 GB and ~46 s in quality
  mode. A real laptop is faster.
- **A measured ensemble.** Depth Anything V2 and MiDaS, aligned by
  least squares and fused by per-pixel median: +1.5 δ1 points on our
  protocol (0.802 to 0.817, 40 images).
- **An original quality chain.** Region consolidation by planes
  fitted on MobileSAM masks, a TEED edge barrier, and an
  image-guided filter, tuned by A/B comparisons. A stronger setting
  was rejected because it leaked photo texture into the depth.
- **MoGe-2 made usable on CPU.** Its raw output is unusable without
  the official post-processing, which we reimplemented cleanly with
  numpy and scipy only (focal length and shift recovery by
  optimization). That is what provides distances in meters and an
  estimated field of view. Verified on real photos: in a classroom,
  the student in the center is estimated at 1.95 m and the screen at
  11.24 m.
- **Model adapters.** Plugging in another model family takes a small
  adapter (a function that receives the image and returns depth),
  demonstrated with MiDaS, then MoGe-2. Inside the Depth Anything V2
  family, changing size (Small, Base, Large) needs no code change.

The full contribution statement, including what we do not claim, is
in [docs/contribution.md](docs/contribution.md) (French). The model
choice rationale is in [docs/research.md](docs/research.md).

## Measured numbers, honestly

Our first grading protocol systematically undervalued models that
speak in inverse-depth format: we first published δ1 = 0.845 on NYU
Depth V2, when the bias came from our conversion, not from the
model. After correcting with the domain's standard method (each
model converted according to its format, as in the official
publications, identical protocol for all, 30 NYU images):

| Model | δ1 | AbsRel |
|---|---|---|
| Depth Anything V2 Small | 0.959 | 0.055 |
| Depth Anything V2 Base | 0.963 | 0.052 |
| Depth Anything V2 Large | 0.963 | 0.049 |
| MoGe-2 ViT-S | 0.932 | 0.073 |

The gap between the two protocols is documented instead of hidden.
The evaluation harness is `tools/eval.py`.

Field check: on a real photo of a van, DeepRelief estimated the rear
wheel at 3.82 m; an iPhone Measure app read 3.23 m on site. That is
+18%, inside the ±10-25% band we announce. Neither number is
absolute truth, and we say so.

## Limits

- No model training, and no new formula for meters: the conversion
  used is the domain's standard method.
- Distances are estimates (±10-25%), never a substitute for a
  measuring instrument where precision matters.
- The complete output modes (depth map only; map + color; full pack
  with meter-graduated map and true-proportion 3D files) are
  designed and decided; the integration of the distances mode into
  the app is still in progress. The MoGe-2 module itself is built
  and verified.
- Tested on a small Linux virtual machine. Real Mac and Windows
  runs use the provided installers but have not been measured by us
  on physical hardware yet.

## Licenses

The code in this repository is MIT (see [LICENSE](LICENSE)). Model
weights are not redistributed; each user downloads them from the
official source, under that model's license:

- Depth Anything V2 Small: Apache-2.0. Base and Large: CC-BY-NC-4.0
  (non-commercial).
- MoGe-2: MIT. MiDaS: MIT. MobileSAM: Apache-2.0. TEED: MIT.

## Privacy

Everything runs on your computer. Weights are downloaded once from
the official source and verified; inference, meshing, and the web UI
never touch the network (three.js is vendored in `web/vendor/`). No
telemetry.
