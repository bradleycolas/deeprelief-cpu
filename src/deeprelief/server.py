"""Local web server for the DeepRelief interface. Standard library only.

- GET  /api/status    installed features and the license of each model
- POST /api/process   multipart ``photo`` + options -> maps, files, timings
- GET  /api/geometry  last scene as binary: float32 positions, then uint8 colors
- POST /api/effect    ``{"effect": name}`` -> file URL
- POST /api/measure   ``{"a": [u, v], "b": [u, v]}`` -> distances in meters
- GET  /files/<name>  generated maps, effects and 3D files

Binds to 127.0.0.1 and only answers local host names, so no other machine or
website can reach the images. The previous result is deleted when a new image
is processed, and the last one when the server stops.
"""

from __future__ import annotations

import json
import math
import socketserver
import tempfile
import threading
import webbrowser
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

from deeprelief import catalog, pipeline
from deeprelief.geometry import to_y_up
from deeprelief.metric import measure
from deeprelief.paths import models_dir

HOST = "127.0.0.1"
PORT = 8765
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".png": "image/png",
    ".gif": "image/gif",
    ".glb": "model/gltf-binary",
}


class RequestError(Exception):
    """A problem to report to the client, with its HTTP status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def parse_multipart(body: bytes, content_type: str) -> dict[str, tuple[str | None, bytes]]:
    """Form fields: name -> (filename or None, content)."""
    header = b"Content-Type: " + content_type.encode("latin1") + b"\r\n\r\n"
    message = BytesParser(policy=HTTP).parsebytes(header + body)
    if not message.is_multipart():
        raise RequestError(400, "expected multipart/form-data")
    fields = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            fields[str(name)] = (part.get_filename(), part.get_payload(decode=True) or b"")
    return fields


def viewer_geometry(shape: pipeline.Geometry) -> tuple[bytes, int]:
    """Pack the cloud for the viewer: median depth at the origin, scaled to 1.

    The viewer camera then starts at distance 1, exactly where the photo was
    taken. Downloads keep the coordinates in meters.
    """
    points, colors = shape.points, shape.colors
    if len(points) == 0:
        return b"", 0
    pivot = float(np.median(points[:, 2]))
    centered = to_y_up(points - np.array([0, 0, pivot], dtype=np.float32)) / pivot
    return centered.astype("<f4").tobytes() + colors.astype(np.uint8).tobytes(), len(points)


class Session:
    """The current scene and its files. One image is processed at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.scene: pipeline.Scene | None = None
        self.geometry = b""
        self._folder: tempfile.TemporaryDirectory | None = None

    @property
    def folder(self) -> Path | None:
        return Path(self._folder.name) if self._folder else None

    def close(self) -> None:
        if self._folder:
            self._folder.cleanup()
        self._folder, self.scene, self.geometry = None, None, b""

    def require_scene(self) -> tuple[pipeline.Scene, Path]:
        if self.scene is None or self.folder is None:
            raise RequestError(409, "process an image first")
        return self.scene, self.folder

    def process(self, name: str, content: bytes, output: str, options: pipeline.Options) -> dict:
        suffix = Path(name).suffix.lower()
        if suffix not in IMAGE_TYPES:
            raise RequestError(415, f"unsupported image type: {suffix or 'none'}")
        folder = tempfile.TemporaryDirectory(prefix="deeprelief-")
        try:
            root = Path(folder.name)
            upload = root / f"upload{suffix}"
            upload.write_bytes(content)
            scene = pipeline.analyze(upload, options)
            stem = root / (Path(name).stem or "image")
            files = {"depth": pipeline.save_depth_map(scene, root / "depth.png")}
            if output != "map":
                files["color"] = pipeline.save_color_map(scene, root / "color.png")
            shape = pipeline.build_geometry(scene)
            if scene.depth_m is not None:
                files["ply"], files["glb"] = pipeline.save_3d_files(scene, shape, stem)
            geometry, count = viewer_geometry(shape)
        except BaseException:
            folder.cleanup()
            raise
        self.close()
        self._folder, self.scene, self.geometry = folder, scene, geometry
        height, width = scene.rgb.shape[:2]
        return {
            "files": {key: f"/files/{path.name}" for key, path in files.items()},
            "points": count,
            "seconds": round(scene.seconds, 1),
            "width": width,
            "height": height,
            "fov_y": math.degrees(2 * math.atan(height / 2 / scene.intrinsics.fy)),
            "meters": scene.depth_m is not None,
            "camera": scene.intrinsics.source,
            "focal_known": scene.intrinsics.from_file,
        }


def status() -> dict:
    root = models_dir()
    return {
        "bundles": {
            name: all(catalog.MODELS[key].is_installed(root) for key in keys)
            for name, keys in catalog.BUNDLES.items()
        },
        "models": [
            {
                "key": spec.key,
                "title": spec.title,
                "license": spec.license,
                "commercial_use": spec.commercial_use,
                "installed": spec.is_installed(root),
            }
            for spec in catalog.MODELS.values()
        ],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "DeepRelief"
    session: Session
    web_dir: Path

    def log_message(self, *args: object) -> None:  # quiet by default
        pass

    def _send(self, body: bytes, content_type: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: object, code: int = 200) -> None:
        self._send(json.dumps(payload).encode(), "application/json", code)

    def _send_file(self, root: Path, name: str) -> None:
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise RequestError(404, "not found")
        self._send(
            path.read_bytes(), CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        )

    def _body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise RequestError(411, "missing Content-Length") from None
        if not 0 < length <= MAX_UPLOAD_BYTES:
            raise RequestError(413, f"limit: {MAX_UPLOAD_BYTES // 2**20} MB")
        return self.rfile.read(length)

    def _json_body(self) -> dict:
        try:
            payload = json.loads(self._body())
        except ValueError:
            raise RequestError(400, "invalid JSON") from None
        if not isinstance(payload, dict):
            raise RequestError(400, "expected a JSON object")
        return payload

    def _dispatch(self, routes: dict, fallback) -> None:
        path = unquote(urlsplit(self.path).path)
        try:
            host = urlsplit(f"//{self.headers.get('Host', '')}").hostname
            if host not in {"127.0.0.1", "localhost"}:
                raise RequestError(403, "local access only")
            if path in routes:
                routes[path]()
            else:
                fallback(path)
        except RequestError as e:
            self._json({"error": str(e)}, e.status)
        except BrokenPipeError:
            pass
        except (OSError, ValueError, RuntimeError) as e:
            self._json({"error": str(e)}, 422)
        except Exception as e:  # report a bug to the page instead of hanging it
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_GET(self) -> None:
        def static(path: str) -> None:
            if path.startswith("/files/"):
                _, folder = self.session.require_scene()
                self._send_file(folder, path.removeprefix("/files/"))
            else:
                self._send_file(self.web_dir, path.lstrip("/") or "index.html")

        def geometry() -> None:
            self.session.require_scene()
            self._send(self.session.geometry, "application/octet-stream")

        self._dispatch(
            {"/api/status": lambda: self._json(status()), "/api/geometry": geometry}, static
        )

    def do_POST(self) -> None:
        def missing(_path: str) -> None:
            raise RequestError(404, "not found")

        self._dispatch(
            {
                "/api/process": self._process,
                "/api/effect": self._effect,
                "/api/measure": self._measure,
            },
            missing,
        )

    def _process(self) -> None:
        fields = parse_multipart(self._body(), self.headers.get("Content-Type", ""))
        if "photo" not in fields:
            raise RequestError(400, "missing 'photo' field")

        def text(name: str, default: str) -> str:
            return fields[name][1].decode("utf-8", "replace").strip() if name in fields else default

        output = text("output", "map")
        if output not in {"map", "color", "distance"}:
            raise RequestError(400, f"unknown output: {output}")
        options = pipeline.Options(
            model=text("model", "small"),
            quality=text("quality", "0") == "1",
            distance=output == "distance",
            power=text("power", "balanced"),
        )
        filename, content = fields["photo"]
        with self.session.lock:
            result = self.session.process(Path(filename or "").name, content, output, options)
        self._json(result)

    def _effect(self) -> None:
        name = self._json_body().get("effect")
        if name not in pipeline.EFFECTS:
            raise RequestError(400, f"unknown effect: {name}")
        with self.session.lock:
            scene, folder = self.session.require_scene()
            path = pipeline.save_effect(scene, name, folder / "effect")
        self._json({"file": f"/files/{path.name}"})

    def _measure(self) -> None:
        payload = self._json_body()
        try:
            (ax, ay), (bx, by) = payload["a"], payload["b"]
            a, b = (float(ax), float(ay)), (float(bx), float(by))
        except (KeyError, TypeError, ValueError):
            raise RequestError(400, "expected two points: a and b") from None
        with self.session.lock:
            scene, _ = self.session.require_scene()
        if scene.depth_m is None:
            raise RequestError(409, "this result has no distances")
        result = measure(scene.depth_m, scene.intrinsics, a, b)
        self._json(
            {
                "distance_m": result.distance_m,
                "camera_to_a_m": result.camera_to_a_m,
                "camera_to_b_m": result.camera_to_b_m,
            }
        )


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        """Bind without the reverse DNS lookup of ``HTTPServer``.

        That lookup only fills ``server_name``, unused here, and can block the
        start for half a minute on some networks.
        """
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def create_server(web_dir: Path, port: int = PORT) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"session": Session(), "web_dir": Path(web_dir)})
    return LocalServer((HOST, port), handler)


def serve_forever(web_dir: str | Path, port: int = PORT, open_browser: bool = True) -> None:
    """Serve the interface until Ctrl-C."""
    server = create_server(Path(web_dir), port)
    url = f"http://{HOST}:{server.server_address[1]}/"
    print(f"DeepRelief is running at {url}  (Ctrl-C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.RequestHandlerClass.session.close()
        server.server_close()
