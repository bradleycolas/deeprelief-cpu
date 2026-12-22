# Evaluation

The accuracy tables come from `tools/eval.py` and can be reproduced. The
images were not used to choose any setting.

## Data and protocol

- NYU Depth V2, 57 indoor images with ground truth measured by a depth
  sensor: indices 3 to 395 of the validation split, one in seven.
- Neighboring images of the split can show the same room, so the intervals
  are somewhat optimistic.
- Eigen center crop, distances up to 10 m, metrics averaged over images, 95%
  bootstrap intervals.
- **δ1**: share of pixels within 25% of the true value, higher is better.
  **AbsRel**: mean relative error, lower is better.

## Shape of the depth map

Relative models have no unit. Following the standard protocol, each
prediction is aligned to the ground truth with a scale and a shift, in
inverse depth for the models that output inverse depth.

| Method | δ1 | 95% interval | AbsRel |
|---|---|---|---|
| Depth Anything V2 Small (default) | 0.945 | 0.925 to 0.963 | 0.067 |
| Depth Anything V2 Base | 0.950 | 0.929 to 0.968 | 0.063 |
| MiDaS SwinV2 Tiny | 0.913 | 0.887 to 0.935 | 0.090 |
| MoGe-2 ViT-S | 0.920 | 0.879 to 0.951 | 0.075 |
| Small + MiDaS (`--ensemble`) | 0.942 | 0.921 to 0.959 | 0.071 |
| Small + refinement (`--quality`) | 0.947 | 0.927 to 0.964 | 0.069 |

What we conclude:

- The intervals overlap widely: 57 images do not rank these methods finely.
- Fusion with MiDaS does not improve accuracy. It is an option, not a default.
- Object refinement does not improve accuracy either. Its benefit is visual:
  sharper contours and more regular surfaces.

## Distances in meters

Here **nothing is aligned**: these are the distances the application
displays, compared with the sensor.

| Focal length | Mean error | 95% interval | Median error | Images under 25% error |
|---|---|---|---|---|
| Known, as with EXIF | 11% | 10% to 13% | 10% | 98% |
| Estimated from the image | 13% | 11% to 15% | 13% | 91% |

What these figures do not say:

- They cover indoor scenes only. Outdoor accuracy has not been measured on a
  data set.
- They are averages over a whole image. A single measurement can be further
  off, especially near the edge of an object.
- Very distant elements are underestimated: buildings on the horizon can come
  out at a few dozen meters.

One field check, outdoors: the wheel of a van was read at 3.23 m by a phone
measuring application and estimated at 4.1 m, 27% more. The phone was
asking to move closer, so neither value is a reference.

## Time and memory

One 1179 x 1572 image on a Mac with 12 cores and 16 GB of memory, whole
command, models already installed. Memory is the peak of the largest process.

| Command | Time | Peak memory |
|---|---|---|
| Depth map | 1 s | 0.7 GB |
| `--distance` | 3 s | 1.0 GB |
| `--quality` | 6 s | 1.6 GB |

## Reproduce

Place the validation files of
[sayakpaul/nyu_depth_v2](https://huggingface.co/datasets/sayakpaul/nyu_depth_v2)
in `data/nyu/`, then:

```bash
.venv/bin/python -m pip install -e ".[eval]"
.venv/bin/python tools/eval.py relative --method small --start 3 --step 7 --limit 57
.venv/bin/python tools/eval.py metric --method anchored --camera known --start 3 --step 7 --limit 57
```
