"""DeepRelief: turn a photo into 3D, locally, on CPU.

Pipeline stages, kept as importable library code (no UI here):

- ``depth``: ONNX Runtime inference, relative depth map from a photo.
- ``camera``: pinhole intrinsics, EXIF-first with a documented heuristic fallback.
- ``geometry``: depth map -> point cloud -> discontinuity-aware relief mesh.
- ``export``: PLY / GLB writers and PNG preview rendering.
- ``pipeline``: one-call orchestration used by both the CLI and the web server.
- ``server``: stdlib-only local web server (Three.js viewer + JSON API).

Part of Brad's Lens series: measured honestly, no cherry-picking.
"""

__version__ = "0.1.0"
