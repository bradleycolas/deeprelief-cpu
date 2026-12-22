# DeepRelief

**One image, meters, a 3D model. Entirely local.**

DeepRelief converts a single image into a depth map, distances
expressed in meters, and a three-dimensional model, with no cloud,
no graphics processor, and no LiDAR. All processing takes place on
your computer, using the processor only.

## What DeepRelief is for

- **Measure.** From an image, determine the distance between two
  points: the height of a building or a tree without a ladder or
  scaffolding, the width of a room measured from an image taken
  during a visit, the distance to an element that is inaccessible
  or dangerous to reach, or dimensions taken from construction-site
  images, without returning to the site.
- **See in depth.** Visualize the geometry of a scene: a
  black-and-white map and a color map, where each color corresponds
  to a distance in meters, accompanied by its legend.
- **Rebuild in 3D.** Obtain PLY and GLB files in true proportions,
  usable in any 3D software, to archive a place, digitize an
  object, or prepare a 3D print.
- **Create effects.** Portrait blur, depth fog, an image animated
  by parallax.

## Integrations

- **Autonomous robots.** A robot sends its images to DeepRelief
  and receives in return the distances to obstacles, in order to
  navigate without LiDAR. This approach suits slow robots:
  autonomous vacuum cleaners, indoor delivery robots, warehouse
  robots.
- **Self-driving cars.** Additional perception for prototypes:
  distance estimation using a plain camera, where no LiDAR is
  installed.
- **Drones.** Evaluation of distances to the ground and to
  obstacles during flight, from a single onboard camera.
- **Real estate and interior design.** Estimation of a home's
  dimensions from the images of a listing, before the visit.
- **E-commerce.** Presentation of an item in 3D, with its true
  dimensions established from its images.
- **Augmented reality.** Placement of a virtual object at the exact
  distance and scale within a real scene.
- **Accessibility.** Indication of the distance of surrounding
  objects to a visually impaired person, from an image taken with
  their phone.
