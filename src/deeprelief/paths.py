"""Location of the model weights, shared by every estimator.

Weights live next to the project, never inside the installed package, so the
location is not derived from site-packages. Resolution order:

1. ``DEEPRELIEF_MODELS``: the models directory itself (``main.py`` sets it);
2. ``models/`` in the source checkout this package is imported from;
3. ``models/`` under the current working directory.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "DEEPRELIEF_MODELS"


def models_dir() -> Path:
    """Directory holding the ONNX files."""
    env = os.environ.get(ENV_VAR)
    if env:
        return Path(env).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").is_file():
        return checkout / "models"
    return Path.cwd() / "models"


def require_model(path: str | Path | None, default_name: str, bundle: str) -> Path:
    """Resolve a model file, or raise with the command that installs it."""
    resolved = Path(path) if path else models_dir() / default_name
    if not resolved.is_file():
        raise FileNotFoundError(
            f"model not found: {resolved}\nInstall it with: python main.py --install {bundle}"
        )
    return resolved
