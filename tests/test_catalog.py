"""Catalog and installer: licenses, pinning, explicit consent."""

import sys
from pathlib import Path

import pytest

from deeprelief import catalog
from deeprelief.paths import ENV_VAR, models_dir, require_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import install_models  # noqa: E402
import setup_project  # noqa: E402


def test_every_checkpoint_is_pinned() -> None:
    for spec in catalog.MODELS.values():
        assert len(spec.checkpoint.sha256) == 64
        assert spec.checkpoint.url.startswith("https://")
        assert "/main/" not in spec.checkpoint.url and "/master/" not in spec.checkpoint.url
        assert spec.outputs and (setup_project.ROOT / spec.export[0]).is_file()


def test_noncommercial_licenses_are_flagged() -> None:
    for spec in catalog.MODELS.values():
        assert spec.commercial_use == ("-NC" not in spec.license)
        assert ("NON-COMMERCIAL" in catalog.describe(spec)) != spec.commercial_use


def test_default_install_allows_any_use() -> None:
    assert all(spec.commercial_use for spec in catalog.resolve(["quality"]))


def test_resolve_merges_and_rejects_unknown_names() -> None:
    keys = [spec.key for spec in catalog.resolve(["quality", "distance"])]
    assert keys == ["small", "mobilesam", "teed", "moge"]
    with pytest.raises(ValueError, match="unknown"):
        catalog.resolve(["huge"])


def test_noncommercial_needs_consent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(install_models, "MODELS", tmp_path)
    monkeypatch.setattr(install_models, "install", lambda spec: pytest.fail("downloaded"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert install_models.main(["distance"]) == 1


def test_models_dir_and_missing_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    assert models_dir() == tmp_path.resolve()
    with pytest.raises(FileNotFoundError, match="--install quality"):
        require_model(None, "teed.onnx", "quality")


@pytest.mark.parametrize("version,ok", [((3, 11), False), ((3, 12), True), ((3, 15), False)])
def test_supported_python_range(version: tuple[int, int], ok: bool) -> None:
    if ok:
        setup_project.check_python(version)
    else:
        with pytest.raises(setup_project.SetupError):
            setup_project.check_python(version)
