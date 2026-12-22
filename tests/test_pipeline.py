"""Pipeline and server, with fake networks: no model needed."""

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from deeprelief import pipeline
from deeprelief.moge import MoGeResult
from deeprelief.server import create_server


def _disparity(rgb: np.ndarray, options: pipeline.Options) -> np.ndarray:
    h, w = rgb.shape[:2]
    return np.linspace(0.2, 1.0, h, dtype=np.float32)[:, None].repeat(w, axis=1)


def _metric(rgb: np.ndarray, num_tokens: int, focal_px: float | None = None) -> MoGeResult:
    depth = 2.0 / _disparity(rgb, pipeline.Options())
    depth[:5] = np.inf  # sky
    return MoGeResult(depth=depth, fov_x_deg=90.0)


@pytest.fixture(autouse=True)
def fake_networks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "relative_disparity", _disparity)
    monkeypatch.setattr(pipeline, "predict_isolated", _metric)


@pytest.fixture
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.jpg"
    Image.fromarray(np.full((60, 80, 3), 128, dtype=np.uint8)).save(path)
    return path


def test_distance_scene_uses_estimated_field_of_view(photo: Path) -> None:
    scene = pipeline.analyze(photo, pipeline.Options(distance=True))
    assert scene.intrinsics.fx == pytest.approx(40.0)  # 80 px wide at 90 degrees
    assert scene.depth_m[-1, 0] == pytest.approx(2.0, rel=1e-3)
    assert np.isinf(scene.depth_m[0]).all()


def test_distance_scene_prefers_exif_focal(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif.get_ifd(0x8769)[41989] = 24
    path = tmp_path / "phone.jpg"
    Image.new("RGB", (80, 60)).save(path, exif=exif)
    scene = pipeline.analyze(path, pipeline.Options(distance=True))
    assert scene.intrinsics.source == "exif-35mm"
    assert scene.intrinsics.fx == pytest.approx(24 / 43.267 * 100, rel=1e-3)


def test_phone_orientation_is_applied(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "portrait.jpg"
    Image.new("RGB", (80, 60)).save(path, exif=exif)
    scene = pipeline.analyze(path)
    assert scene.rgb.shape == (80, 60, 3) and scene.source_size == (60, 80)


def test_3d_files_are_upright_and_need_distances(photo: Path, tmp_path: Path) -> None:
    import trimesh

    relative = pipeline.analyze(photo)
    with pytest.raises(ValueError, match="need distances"):
        pipeline.save_3d_files(relative, pipeline.build_geometry(relative), tmp_path / "x")

    scene = pipeline.analyze(photo, pipeline.Options(distance=True))
    _, glb = pipeline.save_3d_files(scene, pipeline.build_geometry(scene), tmp_path / "x")
    vertices = trimesh.load(glb, force="mesh", process=False).vertices
    assert (vertices[:, 2] < 0).all()  # in front of a glTF camera
    assert vertices[0, 1] > vertices[-1, 1]  # the top row of the image is on top


@pytest.fixture
def server(tmp_path: Path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("home")
    (tmp_path / "secret.txt").write_text("secret")
    instance = create_server(web, port=0)
    threading.Thread(target=instance.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{instance.server_address[1]}"
    instance.shutdown()
    instance.RequestHandlerClass.session.close()
    instance.server_close()


def _request(url: str, data: bytes | None = None, **headers: str) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url, data, {key.replace("_", "-"): value for key, value in headers.items()}
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _process(server: str, photo: Path, name: str = "photo.jpg", **fields: str) -> tuple[int, dict]:
    body = b""
    for key, value in fields.items():
        body += f'--B\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
    body += (
        f'--B\r\nContent-Disposition: form-data; name="photo"; filename="{name}"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode()
    body += photo.read_bytes() + b"\r\n--B--\r\n"
    code, payload = _request(
        f"{server}/api/process", body, Content_Type="multipart/form-data; boundary=B"
    )
    return code, json.loads(payload)


def test_server_distance_flow(server: str, photo: Path) -> None:
    code, result = _process(server, photo, output="distance")
    assert code == 200 and result["meters"]
    assert set(result["files"]) == {"depth", "color", "ply", "glb"}
    for url in result["files"].values():
        assert _request(server + url)[0] == 200
    code, cloud = _request(f"{server}/api/geometry")
    assert code == 200 and len(cloud) == result["points"] * 15

    points = json.dumps({"a": [0.25, 0.9], "b": [0.75, 0.9]}).encode()
    code, payload = _request(f"{server}/api/measure", points)
    measured = json.loads(payload)
    assert code == 200
    # Same row, same depth z: 40 px apart with a 40 px focal is exactly z.
    # Each point is 20 px aside and 24 px below the center.
    ray = np.sqrt(1 + (20 / 40) ** 2 + (24 / 40) ** 2)
    assert measured["camera_to_a_m"] == pytest.approx(measured["distance_m"] * ray, rel=1e-3)

    code, payload = _request(f"{server}/api/effect", b'{"effect": "fog"}')
    assert code == 200 and _request(server + json.loads(payload)["file"])[0] == 200


def test_server_map_only_has_no_meters(server: str, photo: Path) -> None:
    code, result = _process(server, photo, output="map")
    assert code == 200 and set(result["files"]) == {"depth"}
    points = json.dumps({"a": [0.1, 0.1], "b": [0.2, 0.2]}).encode()
    assert _request(f"{server}/api/measure", points)[0] == 409


def test_server_rejects_bad_requests(server: str, photo: Path) -> None:
    assert _request(f"{server}/", Host="example.com")[0] == 403
    assert _request(f"{server}/%2e%2e/secret.txt")[0] == 404
    assert _request(f"{server}/api/geometry")[0] == 409
    assert _request(f"{server}/api/measure", b"not json")[0] == 400
    assert _process(server, photo, name="photo.exe")[0] == 415
    assert _process(server, photo, output="hologram")[0] == 400
    assert _process(server, photo, model="huge")[0] == 422


def test_server_deletes_the_previous_image(server: str, photo: Path) -> None:
    _process(server, photo, name="first.jpg", output="distance")
    assert _request(f"{server}/files/first.glb")[0] == 200
    _process(server, photo, name="second.jpg", output="map")
    assert _request(f"{server}/files/first.glb")[0] == 404
