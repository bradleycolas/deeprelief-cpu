"""Local web server for the DeepRelief viewer. Standard library only.

Serves the static viewer in web/ and a small JSON API:

- GET  /api/health    -> {"ok": true, "model": "<onnx path or null>"}
- POST /api/process   -> multipart field "photo"; runs the pipeline and returns
                         {"ply": url, "glb": url, "preview": url, "points": n,
                          "seconds": t, "geometry": url}
- GET  /api/geometry  -> last result as JSON {positions, colors} (viewer-space,
                         centered and unit-scaled) for the Three.js viewer, so no
                         GLTF loader is needed client-side.
- GET  /dl/<name>      -> download of the generated .ply / .glb / preview PNG.

Nothing is uploaded anywhere: the server binds to 127.0.0.1.
"""

from __future__ import annotations

import json
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np

HOST = "127.0.0.1"
PORT = 8765

#: Rejects absurd uploads before they fill memory.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

#: Cap for the viewer JSON payload; evenly subsampled, evenly honest.
VIEWER_MAX_POINTS = 60_000

_state_lock = threading.Lock()
_last_geometry_path: Path | None = None
_last_workdir: Path | None = None
_estimator: object | None = None
_model_path: Path | None = None
_web_dir: Path | None = None


def _resolve_web_dir() -> Path:
    if _web_dir is not None:
        return _web_dir
    candidate = Path.cwd() / "web"
    if (candidate / "index.html").is_file():
        return candidate
    return Path(__file__).resolve().parent.parent.parent / "web"  # dev fallback


def _resolve_model_path() -> Path:
    from deeprelief.depth import default_model_path

    if _model_path is not None:
        return _model_path
    return Path(default_model_path())


def _json(handler: BaseHTTPRequestHandler, payload: object, status: int = 200) -> None:
    body = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _parse_multipart(body: bytes, boundary: bytes) -> dict[str, tuple[str | None, bytes]]:
    """Minimal multipart parser: field name -> (filename or None, content)."""
    fields: dict[str, tuple[str | None, bytes]] = {}
    for part in body.split(b"--" + boundary):
        if b"\r\n\r\n" not in part:
            continue
        head, content = part.split(b"\r\n\r\n", 1)
        if content.endswith(b"\r\n"):
            content = content[:-2]
        headers = head.decode("latin1")
        name: str | None = None
        filename: str | None = None
        for line in headers.split("\r\n"):
            low = line.lower()
            if low.startswith("content-disposition:"):
                for chunk in line.split(";"):
                    chunk = chunk.strip()
                    if chunk.startswith("name="):
                        name = chunk[5:].strip('"')
                    elif chunk.startswith("filename="):
                        filename = chunk[9:].strip('"')
        if name:
            fields[name] = (filename, content)
    return fields


def _viewer_geometry(points: np.ndarray, colors: np.ndarray) -> dict[str, list[float]]:
    """Center + unit-scale the cloud for the viewer. Downloads keep raw coords."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n > VIEWER_MAX_POINTS:
        idx = np.linspace(0, n - 1, VIEWER_MAX_POINTS).astype(np.int64)
        pts = pts[idx]
        col = np.asarray(colors, dtype=np.float64)[idx] / 255.0
    else:
        col = np.asarray(colors, dtype=np.float64) / 255.0
    pts = pts - pts.mean(axis=0)
    span = float(np.abs(pts).max()) or 1.0
    return {"positions": (pts / span).ravel().tolist(), "colors": col.ravel().tolist()}


class _Handler(BaseHTTPRequestHandler):
    server_version = "DeepRelief/0.1"

    def log_message(self, *args: object) -> None:  # quiet by default
        pass

    def _serve_file(self, path: Path, content_type: str) -> None:
        try:
            data = path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            model = _resolve_model_path()
            _json(self, {"ok": True, "model": str(model) if model.is_file() else None})
            return
        if self.path == "/api/geometry":
            with _state_lock:
                workdir = _last_workdir
            if workdir is None:
                _json(self, {"error": "no photo processed yet"}, status=400)
                return
            try:
                payload = json.loads((workdir / "geometry.json").read_text())
            except OSError:
                _json(self, {"error": "geometry not ready"}, status=404)
                return
            _json(self, payload)
            return
        if self.path.startswith("/dl/"):
            name = unquote(self.path[len("/dl/") :])
            with _state_lock:
                workdir = _last_workdir
            if workdir is None or "/" in name or "\\" in name:
                self.send_error(404)
                return
            path = workdir / name
            ctype = {
                ".ply": "application/octet-stream",
                ".glb": "model/gltf-binary",
                ".png": "image/png",
            }.get(path.suffix, "application/octet-stream")
            self._serve_file(path, ctype)
            return
        rel = self.path.lstrip("/") or "index.html"
        if ".." in rel:
            self.send_error(404)
            return
        path = _resolve_web_dir() / rel
        ctype = {
            ".html": "text/html",
            ".js": "text/javascript",
            ".css": "text/css",
        }.get(path.suffix, "application/octet-stream")
        self._serve_file(path, ctype)

    def _do_effect(self) -> None:
        """POST /api/effect: multipart photo + effect name -> effect image.

        Effects: portrait (PNG), fog (PNG), parallax (GIF). Depth is estimated
        with the shared DA-V2 estimator; everything stays local.
        """
        import io as _io

        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype or "boundary=" not in ctype:
            _json(self, {"error": "expected multipart/form-data"}, status=400)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            _json(self, {"error": "bad Content-Length"}, status=400)
            return
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            _json(self, {"error": "upload must be 1 byte..25 MB"}, status=413)
            return
        boundary = ctype.split("boundary=")[1].strip().encode()
        body = self.rfile.read(length)
        fields = _parse_multipart(body, boundary)
        if "photo" not in fields:
            _json(self, {"error": "missing 'photo' field"}, status=400)
            return
        effect = fields.get("effect", (None, b""))[1].decode("utf-8", "replace").strip()
        if effect not in {"portrait", "fog", "parallax"}:
            _json(self, {"error": f"unknown effect: {effect}"}, status=400)
            return

        global _estimator
        try:
            import numpy as np
            from PIL import Image

            from deeprelief.camera import default_intrinsics
            from deeprelief.depth import DepthEstimator
            from deeprelief.effects import depth_fog, parallax_gif, portrait_blur
            from deeprelief.pipeline import fit_working_size

            _, content = fields["photo"]
            rgb_full = np.asarray(Image.open(_io.BytesIO(content)).convert("RGB"))
            h, w = rgb_full.shape[:2]
            rgb, _ = fit_working_size(rgb_full, default_intrinsics(w, h))
            if _estimator is None:
                _estimator = DepthEstimator(_resolve_model_path())
            disparity = _estimator.predict(rgb).depth

            if effect == "parallax":
                buf = _io.BytesIO()
                # parallax_gif writes to a path; use a temp file.
                import tempfile as _tf

                with _tf.NamedTemporaryFile(suffix=".gif", delete=False) as tf:
                    tmp = Path(tf.name)
                try:
                    parallax_gif(rgb, disparity, str(tmp))
                    data = tmp.read_bytes()
                finally:
                    tmp.unlink(missing_ok=True)
                content_type = "image/gif"
            else:
                if effect == "portrait":
                    out = portrait_blur(rgb, disparity)
                else:
                    out = depth_fog(rgb, disparity)
                buf = _io.BytesIO()
                Image.fromarray(out).save(buf, format="PNG")
                data = buf.getvalue()
                content_type = "image/png"
        except FileNotFoundError as e:
            _json(self, {"error": str(e)}, status=500)
            return
        except Exception as e:
            _json(self, {"error": f"effect failed: {e}"}, status=500)
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        if self.path == "/api/effect":
            self._do_effect()
            return
        if self.path != "/api/process":
            self.send_error(404)
            return
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype or "boundary=" not in ctype:
            _json(self, {"error": "expected multipart/form-data"}, status=400)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            _json(self, {"error": "bad Content-Length"}, status=400)
            return
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            _json(self, {"error": "upload must be 1 byte..25 MB"}, status=413)
            return
        boundary = ctype.split("boundary=")[1].strip().encode()
        body = self.rfile.read(length)
        fields = _parse_multipart(body, boundary)
        if "photo" not in fields:
            _json(self, {"error": "missing 'photo' field"}, status=400)
            return
        filename, content = fields["photo"]
        suffix = Path(filename or "photo").suffix or ".jpg"
        if suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            _json(self, {"error": f"unsupported image type: {suffix}"}, status=400)
            return
        quality = False
        if "quality" in fields:
            quality = fields["quality"][1].decode("utf-8", "ignore").strip().lower() in {
                "1",
                "true",
                "on",
                "yes",
            }

        global _last_geometry_path, _last_workdir, _estimator
        workdir = Path(tempfile.mkdtemp(prefix="deeprelief-"))
        upload = workdir / f"upload{suffix.lower()}"
        upload.write_bytes(content)
        try:
            from deeprelief.depth import DepthEstimator
            from deeprelief.pipeline import process_photo_arrays

            if _estimator is None:
                _estimator = DepthEstimator(_resolve_model_path())
            result, points, colors = process_photo_arrays(
                upload,
                output_dir=workdir,
                estimator=_estimator,  # type: ignore[arg-type]
                model_path=_resolve_model_path(),
                quality=quality,
            )
        except FileNotFoundError as e:
            _json(self, {"error": str(e)}, status=500)
            return
        except Exception as e:  # pipeline bug: report, don't crash the server
            _json(self, {"error": f"processing failed: {e}"}, status=500)
            return

        (workdir / "geometry.json").write_text(json.dumps(_viewer_geometry(points, colors)))

        def dl(name: str) -> str:
            return f"/dl/{name}"

        with _state_lock:
            _last_workdir = workdir
            _last_geometry_path = workdir / "geometry.json"
        _json(
            self,
            {
                "ply": dl(Path(result["ply"]).name),
                "glb": dl(Path(result["glb"]).name),
                "preview": dl(Path(result["preview"]).name),
                "points": result["points"],
                "seconds": result["seconds"],
                "geometry": "/api/geometry",
            },
        )


def open_viewer(port: int = PORT) -> None:
    webbrowser.open(f"http://{HOST}:{port}/")


def serve_forever(
    port: int = PORT,
    open_browser: bool = True,
    model_path: str | Path | None = None,
    web_dir: str | Path | None = None,
) -> None:
    """Serve the viewer until Ctrl-C. Binds to 127.0.0.1 only."""
    global _model_path, _web_dir
    _model_path = Path(model_path) if model_path is not None else None
    _web_dir = Path(web_dir) if web_dir is not None else None
    server = ThreadingHTTPServer((HOST, port), _Handler)
    url = f"http://{HOST}:{port}/"
    print(f"DeepRelief viewer at {url}  (Ctrl-C to stop)")
    if open_browser:
        open_viewer(port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
