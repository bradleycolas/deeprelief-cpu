# DeepRelief

**One image, meters, a 3D model. Entirely local.**

DeepRelief converts a single image into a depth map, estimated
distances in meters, and a three-dimensional model, with no cloud,
no graphics processor, and no LiDAR. All processing takes place on
your computer, using the processor only.

## What DeepRelief is for

- **Measure.** From an image, estimate the distance between two
  points: the width of a room seen during a visit, the size of a
  piece of furniture, the distance to an element that is hard to
  reach. These are orders of magnitude, not survey measurements.
- **See in depth.** Visualize the geometry of a scene: a
  black-and-white map and a color map, where each color corresponds
  to a distance in meters, accompanied by its legend.
- **Rebuild in 3D.** Obtain PLY and GLB files in estimated true
  proportions, usable in common 3D software. The model shows what the
  camera saw: hidden sides stay empty.
- **Create effects.** Portrait blur, depth fog, an image animated
  by parallax.

## Possible uses

These are directions the architecture lends itself to, not finished
products.

- **Real estate and interior design.** A first idea of the dimensions
  of a room from the images of a listing, before the visit.
- **Slow robots.** A robot that moves, stops, looks and moves again can
  receive estimated distances from a single camera. The processing time
  rules out fluid navigation, and safety requires dedicated sensors.
- **Augmented reality and visual effects.** Placing an element at a
  plausible depth and scale in a real scene.
- **Image editing.** Blur, fog and relighting driven by depth.
- **Teaching.** Showing what a computer infers about depth from a single
  image, and where it is wrong.
