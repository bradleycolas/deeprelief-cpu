<p align="center">
  <img src="assets/deeprelief-logo.jpg" alt="DeepRelief" width="420">
</p>

# DeepRelief CPU

**One image, meters, a 3D model. Entirely local.**

DeepRelief CPU turns a single image into a depth map, estimated
distances in meters, and a 3D model. No cloud, no GPU, no LiDAR:
everything runs on the processor of an ordinary computer.

This is the CPU edition. A GPU edition, with a more advanced
architecture, will live in its own repository.

Français : [docs/description.md](docs/description.md) ·
English: [docs/description-en.md](docs/description-en.md)

<p align="center">
  <img src="assets/deeprelief-demo.gif" alt="The web interface: an image is dropped, two points are clicked, the distance appears, then the 3D model turns" width="800">
</p>

| Before: one image | After: depth map | After: estimated distances | After: 3D model |
|:---:|:---:|:---:|:---:|
| <img src="assets/example-image.jpg" alt="White van in a parking lot, original image" width="200"> | <img src="assets/example-depth.png" alt="Black-and-white depth map of the same scene, near parts lighter" width="200"> | <img src="assets/example-distances.png" alt="Heat map of the same scene, graduated from 3 to 20 meters" width="200"> | <img src="assets/example-3d.png" alt="The same scene as a 3D model, seen from another angle" width="200"> |
| <img src="assets/example-city-image.jpg" alt="People at a lookout in front of the Montreal skyline, original image" width="200"> | <img src="assets/example-city-depth.png" alt="Black-and-white depth map of the lookout, near parts lighter" width="200"> | <img src="assets/example-city-distances.png" alt="Heat map of the lookout, graduated in meters" width="200"> | <img src="assets/example-city-3d.png" alt="The lookout as a 3D model, seen from another angle" width="200"> |

Far distances are underestimated: the towers in the second example are
much farther away than the scale suggests. See [Limits](#limits).

<sub>City image: [Kondiaronk Belvedere, Montreal](https://commons.wikimedia.org/wiki/File:Kondiaronk_Belvedere,_Montreal_city,_Canada.jpg) by Wilfredo Rodríguez, CC0.</sub>

## What it does

| Output | You get |
|---|---|
| **Depth map** | A black-and-white map with reinforced local contrast |
| **Depth map in color** | The same, plus a color heat map of depth |
| **Distances in meters** | A heat map graduated in meters, a ruler between two points, and `.ply` / `.glb` files in estimated true proportions |

An interactive 3D view and depth-driven effects (portrait blur, fog,
parallax GIF, plus tilt-shift) are available with every output.

Distances are **estimates**, never tape-measure values. See
[Accuracy](#accuracy).

## Install

Requires Python 3.12 to 3.14.

**1. Get the project**

```bash
git clone https://github.com/bradleycolas/deeprelief-cpu.git
cd deeprelief-cpu
```

Without Git: [download the ZIP file](https://github.com/bradleycolas/deeprelief-cpu/archive/refs/heads/main.zip),
extract it, then open a terminal in the extracted folder.

**2. Run the setup script**

```bash
# macOS
python3 MacConfig.py --with distance
# Windows
py WindowsConfig.py --with distance
```

The script creates `.venv`, installs the pinned dependencies, then
downloads each model from its official source, verifies its SHA-256
and converts it to ONNX. Running it again is safe: finished steps are
skipped.

Distances need a model whose license forbids commercial use: the
script shows it and asks first. Without `--with distance`, only models
that allow any use are installed.

Models can also be added later:

```bash
python main.py --models               # models, licenses, what is installed
python main.py --install distance     # what distances need
python main.py --install quality      # what object refinement needs
```

Allow about 2 GB of disk space. Once the models are installed, no
internet connection is needed.

## Use

```bash
python main.py                        # web interface on http://127.0.0.1:8765
python main.py photo.jpg              # black-and-white depth map
python main.py photo.jpg --color      # adds the color heat map
python main.py photo.jpg --distance   # adds meters and the 3D files
python main.py photo.jpg --measure 368,967 1025,890   # between two pixels
```

On Windows, replace `python` with `py`.

| Option | Effect |
|---|---|
| `--model small\|base\|large` | Depth network. Small is the default |
| `--power fast\|balanced\|precise` | Effort spent on distances |
| `--quality` | Object-aware refinement, slower |
| `--tta`, `--ensemble` | Mirror averaging, fusion with MiDaS |
| `--portrait`, `--fog`, `--tilt-shift`, `--parallax` | Effects |
| `-o folder` | Where to write the results |

Images straight from a phone or camera work best for distances: their
EXIF data gives the focal length, which makes the estimate more
accurate. Screenshots and images sent through messaging applications
usually lose it, and DeepRelief says so when it is missing.

## How it works

DeepRelief trains no model. Published networks do the seeing; this
project is the system that makes them work together on a CPU.

1. **Relative depth.** Depth Anything V2 runs on overlapping tiles
   whose scale and offset are reconciled, for more detail than a
   single pass.
2. **Metric scale.** MoGe-2 estimates meters and the field of view.
   Its post-processing is reimplemented with numpy and scipy, and uses
   the EXIF focal length when there is one. It runs in a separate
   process, so the two networks never share memory.
3. **Anchoring.** The detailed relative map is tied to the metric one
   with `1 / Z = a * disparity + b`, the standard relation of the
   field, through a fit that resists outliers.
4. **Geometry.** Back-projection with the camera model. Surfaces that
   cross a depth edge are removed, so the foreground is never glued to
   the background.
5. **Optional refinement.** MobileSAM regions and TEED contours guide
   the smoothing, object by object.

What is ours and what is not: [docs/contribution.md](docs/contribution.md)
(French). Why these models: [docs/research.md](docs/research.md).

## Accuracy

Measured on 57 indoor images of NYU Depth V2 that were not used for any
setting. Method, intervals and results that are not in our favor:
[docs/evaluation.md](docs/evaluation.md).

**Distances, exactly as displayed, compared with a depth sensor:**

| Focal length | Mean error | Images under 25% error |
|---|---|---|
| Known, as with EXIF | 11% | 98% |
| Estimated from the image | 13% | 91% |

**Outdoors**, a small check on 11 parked vehicles gives a mean error of
16% on the distance between their wheels, with a worst case of 48% at
night. This is an order of magnitude, not a benchmark. Do not trust
distances beyond a few dozen meters.

**Shape of the depth map**, after the standard scale and shift alignment:
δ1 = 0.945 with Small, 0.950 with Base.

**Time and memory** on a Mac with 12 cores and 16 GB of memory:

| Command | Time | Peak memory |
|---|---|---|
| Depth map | 1 s | 0.7 GB |
| `--distance` | 3 s | 1.0 GB |
| `--quality` | 6 s | 1.6 GB |

## Limits

- One image never contains the true scale. The model infers it from
  what it recognizes, and can be wrong on unusual scenes, miniatures,
  mirrors, glass, or pictures of pictures.
- Far objects, such as a skyline, come out much closer than they are.
- The 3D model is a relief seen from the camera: hidden sides stay
  empty.
- Do not rely on the distances where safety or money depends on them.
- Measured on macOS (Apple Silicon). The Windows installer exists but
  has not been tested on a physical machine. Depth Anything V2 Large
  is supported but has not been re-measured with this version.

## Licenses

The code and architecture of DeepRelief are open source under the MIT
license (see [LICENSE](LICENSE)). The terms that apply to **your use**
depend on the models you choose to run, since each one keeps its own
license. Weights are never redistributed here.

| Model | Used for | License | Commercial use |
|---|---|---|---|
| Depth Anything V2 Small | Depth, default | Apache-2.0 | Yes |
| Depth Anything V2 Base, Large | Depth, more detail | CC-BY-NC-4.0 | No |
| MoGe-2 ViT-S | Distances | CC-BY-NC-SA-4.0 | No |
| MobileSAM | Object refinement | Apache-2.0 | Yes |
| TEED | Object refinement | MIT | Yes |
| MiDaS | Optional fusion | MIT | Yes |

With the default installation and without distances, every model
allows commercial use. Licenses can change: the official model page
prevails.

## Privacy

Images never leave the computer. The web interface only answers the
machine it runs on, three.js is bundled, and there is no telemetry.
The network is used only to install dependencies and models.

## Development

```bash
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
```
