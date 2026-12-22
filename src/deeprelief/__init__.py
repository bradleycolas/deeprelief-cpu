"""DeepRelief CPU: one image to depth, distances in meters and 3D, locally.

- ``catalog``, ``paths``: supported models, their licenses, where they live.
- ``depth``, ``midas``, ``ensemble``: relative depth on ONNX Runtime.
- ``masks``, ``edges``, ``refine``: the quality chain.
- ``moge``, ``metric``: distances in meters.
- ``camera``, ``geometry``, ``export``: 3D reconstruction and files.
- ``effects``: depth renderings and photo effects.
- ``pipeline``: orchestration shared by the command line and the web server.
- ``server``: local web interface, standard library only.
"""

__version__ = "0.2.0"
